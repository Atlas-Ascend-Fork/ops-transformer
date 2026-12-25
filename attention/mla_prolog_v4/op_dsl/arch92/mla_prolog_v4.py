# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""mla_prolog_v4: device computation, Host planning and public integration."""

import atexit
import hashlib
import inspect
import json
import math
import reprlib
import struct
import threading
from dataclasses import dataclass, replace
from enum import Enum
from functools import lru_cache, wraps
from pathlib import Path
from typing import NamedTuple, Optional, Tuple

import cannbotdsl
import torch
from cannbotdsl import (
    Dim,
    MemLoc,
    ProfileSpec,
    RoundingMode,
    Tensor,
    TensorSpec,
    dtypes,
    from_tensor,
)
from cannbotdsl.aot import compile_cache, export
from cannbotdsl.aot.cache import observe_compilations
from cannbotdsl.aot.collection import current_collection
from cannbotdsl.aot.runtime import event as native_event, mode as native_binary_mode
from cannbotdsl.buffer import Buffer
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.lang.constexpr import const_expr, range_constexpr
from cannbotdsl.lang.host import host
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.arch import get_block_idx, get_block_num, get_ctrl, is_aiv, set_ctrl
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl.ops.reg import (
    PackMode,
    RegLayout,
    UnpackMode,
    full_mask,
    update_mask,
    vabs,
    vadd,
    vadds,
    vbitwise_and,
    vcast,
    vdiv,
    vdeinterleave,
    vgather,
    vgather_reg,
    varange,
    vdup,
    vdups,
    veq,
    vload,
    vload_broadcast,
    vload_deinterleave,
    vload_unpack,
    vlt,
    vmax,
    vmem_bar,
    vmul,
    vmuls,
    vreduce_max,
    vreduce_sum,
    vreinterpret,
    vselect,
    vshr,
    vsqrt,
    vstore,
    vstore_first,
    vstore_pack,
    vsub,
)
from cannbotdsl.ops.sync import (
    PIPE,
    cube_sync_all,
    cube_sync_block_arrive,
    cube_sync_block_wait,
    global_sync_all,
    onchip_rewind,
    vec_sync_all,
    vec_sync_block_arrive,
    vec_sync_block_wait,
    vec_sync_pipe,
)
from cannbotdsl.tensor import (
    make_layout,
    make_pointer,
    make_tensor,
    make_tiler,
    tile_slice,
)

if hasattr(torch, "library"):
    import torch_npu
    from torch.library import impl

__all__ = [
    "CacheMode",
    "QkvQuantMode",
    "RopeMode",
    "mla_prolog_v2",
    "torch_mla_prolog_v2",
    "export_mla_prolog_v4",
]

# The vector casts set their own saturation mode while CTRL[60] is clear.
GLOBAL_SATURATION_CTRL = 1 << 60
PA_NZ_PLANE_ELEMS = 16  # One 32-byte NZ plane holds 16 BF16 elements.
KV_LORA = 512
ROPE_DIM_MAX = 64
# Mode 1 stores one FP8 byte per latent element, then BF16 RoPE and four FP32 descales.
KV_BYTES = KV_LORA
DESCALE_BYTES = 16
DTILE_MAX = KV_BYTES + 2 * ROPE_DIM_MAX + DESCALE_BYTES


def dtile_for(rope_dim):
    return KV_BYTES + 2 * rope_dim + DESCALE_BYTES


@jit
def cache_page(cache, page):
    # Pages may have padding between them; select the page before reshaping.
    page_tiler = make_tiler(
        (1, cache.shape[1], 1, cache.shape[3]), alignment=(1, 1, 1, 16)
    )
    return tile_slice(cache, page_tiler, (page, 0, 0, 0))


@jit
def cache_row_view(cache, page):
    return cache_page(cache, page).view((cache.shape[1], cache.shape[3]))


@jit
def write_row_panz(
    cache, cache_index, payload, token, plane_elements=PA_NZ_PLANE_ELEMS
):
    slot = cache_index[token]
    if slot >= 0 and slot < cache.shape[0] * cache.shape[1]:
        block_size = cache.shape[1]
        planes = cache.shape[3] // plane_elements
        page = cache_page(cache, slot // block_size)
        physical = page.view((planes, block_size * plane_elements))
        # Each plane stores all token rows. Copy one 32-byte burst per plane.
        row_tiler = make_tiler((planes, plane_elements), alignment=(1, plane_elements))
        mem_copy(
            tile_slice(physical, row_tiler, (0, slot % block_size)),
            from_tensor(payload, layout=make_layout((planes, plane_elements))),
        )


@jit
def write_cache_row(cache, cache_index, payload, token, row_tiler, cache_mode):
    if cache_mode == 0:
        slot = cache_index[token]
        if slot >= 0 and slot < cache.shape[0] * cache.shape[1]:
            cache_2d = cache_row_view(cache, slot // cache.shape[1])
            valid_payload = from_tensor(
                payload, layout=make_layout((1, cache.shape[3]))
            )
            mem_copy(
                tile_slice(cache_2d, row_tiler, (slot % cache.shape[1], 0)),
                valid_payload,
            )
    else:
        write_row_panz(cache, cache_index, payload, token)


@jit
def write_cache_row_group_fp8(cache, cache_index, payload_read, token, rope_dim):
    slot = cache_index[token]
    if slot >= 0 and slot < cache.shape[0] * cache.shape[1]:
        dtile = dtile_for(rope_dim)
        row_tiler = make_tiler((1, dtile), alignment=(1, DESCALE_BYTES))
        cache_2d = cache_row_view(cache, slot // cache.shape[1])
        payload = from_tensor(payload_read, layout=make_layout((1, dtile)))
        mem_copy(
            tile_slice(cache_2d, row_tiler, (slot % cache.shape[1], 0)),
            payload,
        )


CUBE_BN = 96
CUBE_BK = 128
QB_GROUP_HEADS = 4
BKW = 64
NZ_PANEL_K = 256
QA_DIRECT_PARTS = 4
KVA_GROUP_PANELS = 4
# K=7168 uses 14 splits of four K128 panels per split on the paired M80 path.
KVA_PAIR_PARTS = 14
COMPACT_QR_READY_FLAG = 11
WKB_STREAM_MIN_HEADS = 64

# Ascend GM load cache control codes.
L2_LOAD_LAST_VICTIM = 1
L2_LOAD_PERSISTENT = 2
L2_LOAD_NOTALLOC_KEEP = 4
M_TAIL_ROWS = 16
QB_COLUMNS = 128
CUBE_M_ALIGNMENT = 16
COMPACT_HEAD_ROWS = 5 * CUBE_M_ALIGNMENT  # M80 processes five M16 tiles.

# Each FP32 scale starts a 32-byte UB DMA block.
SCALE_ROW_FLOATS = 8


def nz_tile_width(output_extent):
    for width in (96, 128, 64):
        if output_extent % width == 0:
            return width
    raise ValueError(f"no divisible NZ tile width for O={output_extent}")


def nz_qb_tile_width(output_extent, heads, qkv_quant_mode):
    if qkv_quant_mode == 0 and heads >= WKB_STREAM_MIN_HEADS:
        for width in (256, 192):
            if output_extent % width == 0:
                return width
    return nz_tile_width(output_extent)


def nz_front_tile_width(q_lora, kvr):
    common = math.gcd(int(q_lora), int(kvr))
    for width in (96, 128, 64):
        if common % width == 0:
            return width
    raise ValueError(
        f"no divisible shared front NZ tile width for (Ql={q_lora}, Kvr={kvr})"
    )


@jit
def _load_projection_weight(destination, weight, n, k, n_idx, k_idx, nz, options=None):
    if const_expr(nz):
        mem_copy(
            destination, tile_slice(weight, (k, n), (k_idx, n_idx)), options=options
        )
    else:
        mem_copy(
            destination, tile_slice(weight, (n, k), (n_idx, k_idx)), options=options
        )


@jit
def _weight_operand(panel, nz):
    # GM and L1 use NZ (K, N). The L0B copy consumes the (N, K) operand view.
    return panel.permute(1, 0) if const_expr(nz) else panel


class _WindowProjection:
    """Use compact M64 and M16 MMADs on the live rows of a partial window."""

    @jit
    def window_tile(
        self, a_gm, weight, out_gm, row, column, valid, out_row, m, n, k, first, last
    ):
        a_layout = make_layout((m, k))
        b_layout = make_layout((n, k))
        weight_layout = make_layout((k, n)) if const_expr(self.weight_nz) else b_layout
        c_layout = make_layout((m, n))
        acc = from_tensor(self.c_l0.next_write(), layout=c_layout, data_format="nz")
        for panel in cannbotdsl.range(first, last + 1):
            if panel < last:
                a = from_tensor(
                    self.a_l1.next_write(), layout=a_layout, data_format="nz"
                )
                source = tile_slice(a_gm, (m, k), (row // m, panel))
                mem_copy(
                    a[:valid, None],
                    source[:valid, None],
                    options=copy_options(l2_cache_ctl=L2_LOAD_LAST_VICTIM),
                )
                _load_projection_weight(
                    from_tensor(
                        self.b_l1.next_write(), layout=weight_layout, data_format="nz"
                    ),
                    weight,
                    n,
                    k,
                    column // n,
                    panel,
                    self.weight_nz,
                    options=copy_options(l2_cache_ctl=self.weight_l2_hint),
                )
            if panel > first:
                mem_copy(
                    from_tensor(
                        self.a_l0.next_write(), layout=a_layout, data_format="nz"
                    ),
                    from_tensor(
                        self.a_l1.next_read(), layout=a_layout, data_format="nz"
                    ),
                )
                mem_copy(
                    from_tensor(
                        self.b_l0.next_write(), layout=b_layout, data_format="nz"
                    ),
                    _weight_operand(
                        from_tensor(
                            self.b_l1.next_read(),
                            layout=weight_layout,
                            data_format="nz",
                        ),
                        self.weight_nz,
                    ),
                )
                # Tails only clip transfers. Both inputs and the accumulator
                # retain a compile-time physical pitch on every MMAD.
                matmul(
                    acc,
                    from_tensor(
                        self.a_l0.next_read(), layout=a_layout, data_format="nz"
                    ),
                    from_tensor(
                        self.b_l0.next_read(), layout=b_layout, data_format="nz"
                    ),
                    init=panel == first + 1,
                )
        result = from_tensor(self.c_l0.next_read(), layout=c_layout, data_format="nz")
        dest = out_gm[out_row : out_row + valid, column : column + n]
        mem_copy(dest, result[:valid, None])

    @jit
    def window_columns(
        self, a, w, out, row, column, valid, out_row, m, n, start, end, single_k, split
    ):
        if not split or single_k % CUBE_BK == 0:
            self.window_tile(
                a,
                w,
                out,
                row,
                column,
                valid,
                out_row,
                m,
                n,
                CUBE_BK,
                start // CUBE_BK,
                end // CUBE_BK,
            )
        elif single_k % 64 == 0:
            self.window_tile(
                a, w, out, row, column, valid, out_row, m, n, 64, start // 64, end // 64
            )
        else:
            self.window_tile(
                a, w, out, row, column, valid, out_row, m, n, 32, start // 32, end // 32
            )

    @jit
    def window_rows(
        self, a, w, out, tokens, row_tile, column, n, part, parts, k_total, split, whole
    ):
        single_k = (k_total + parts - 1) // parts
        start = part * single_k
        end = min(start + single_k, k_total)
        # Treat a 49..63-row remainder as one M64 tile. Four M16 tiles
        # would execute the same number of rows and request B four times.
        full = (tokens + M_TAIL_ROWS - 1) // 64
        group_row = part * (out.shape[0] // parts)
        if whole:
            self.window_columns(
                a,
                w,
                out,
                0,
                column,
                tokens,
                group_row,
                self.bm,
                n,
                start,
                end,
                single_k,
                split,
            )
        elif const_expr(self.bm < 64):
            # These profiles have smaller rings. Specialize before lowering
            # the runtime row index so no M64 view is ever built for them.
            tile_rows = min(self.bm, M_TAIL_ROWS)
            row = row_tile * tile_rows
            self.window_columns(
                a,
                w,
                out,
                row,
                column,
                min(tile_rows, tokens - row),
                group_row + row,
                tile_rows,
                n,
                start,
                end,
                single_k,
                split,
            )
        elif row_tile < full:
            row = row_tile * 64
            self.window_columns(
                a,
                w,
                out,
                row,
                column,
                min(64, tokens - row),
                group_row + row,
                64,
                n,
                start,
                end,
                single_k,
                split,
            )
        else:
            row = full * 64 + (row_tile - full) * M_TAIL_ROWS
            self.window_columns(
                a,
                w,
                out,
                row,
                column,
                min(M_TAIL_ROWS, tokens - row),
                group_row + row,
                M_TAIL_ROWS,
                n,
                start,
                end,
                single_k,
                split,
            )

    @jit
    def project_window(
        self,
        a,
        w,
        out,
        tokens,
        k_total,
        n_total,
        width,
        parts,
        split,
        nd_qb,
        block,
        blocks,
    ):
        n_tiles = (n_total + width - 1) // width
        whole = tokens > self.bm - M_TAIL_ROWS and 2 * n_tiles * parts > blocks
        wide = (tokens + M_TAIL_ROWS - 1) // 64 if const_expr(self.bm >= 64) else 0
        row_tiles = (
            1
            if whole
            else wide + (max(0, tokens - wide * 64) + M_TAIL_ROWS - 1) // M_TAIL_ROWS
        )
        for task in cannbotdsl.range(block, row_tiles * parts * n_tiles, blocks):
            row_tile = task // (parts * n_tiles)
            part = task // n_tiles % parts
            column = task % n_tiles * width
            if const_expr(not nd_qb):
                self.window_rows(
                    a,
                    w,
                    out,
                    tokens,
                    row_tile,
                    column,
                    width,
                    part,
                    parts,
                    k_total,
                    split,
                    whole,
                )
            elif column + width <= n_total:
                self.window_rows(
                    a,
                    w,
                    out,
                    tokens,
                    row_tile,
                    column,
                    width,
                    part,
                    parts,
                    k_total,
                    split,
                    whole,
                )
            elif n_total - column == 64:
                self.window_rows(
                    a,
                    w,
                    out,
                    tokens,
                    row_tile,
                    column,
                    64,
                    part,
                    parts,
                    k_total,
                    split,
                    whole,
                )
            else:
                self.window_rows(
                    a,
                    w,
                    out,
                    tokens,
                    row_tile,
                    column,
                    32,
                    part,
                    parts,
                    k_total,
                    split,
                    whole,
                )


class NdProjection(_WindowProjection):
    weight_nz = False

    def __init__(self, bm, l2_hint):
        self.bm = bm
        self.l2_hint = l2_hint
        self.weight_l2_hint = 0
        self.a_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((bm, CUBE_BK)),
            depth=2,
            data_format="nz",
        )
        self.b_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((CUBE_BN, CUBE_BK)),
            depth=2,
            data_format="nz",
        )
        self.a_l0 = RingBuffer(
            MemLoc.L0A, dtypes.bfloat16, make_layout((bm, CUBE_BK)), depth=2
        )
        # L0B consumes B in (N, K) order.
        self.b_l0 = RingBuffer(
            MemLoc.L0B, dtypes.bfloat16, make_layout((CUBE_BN, CUBE_BK)), depth=2
        )
        self.c_l0 = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((bm, CUBE_BN)), depth=2
        )

    @jit
    def project_tile(self, a_gm, weight, out_gm, k_total, n_off, width, m_tile):
        bm = self.bm
        b_layout = make_layout((width, CUBE_BK))
        c_layout = make_layout((bm, width))
        c_view = from_tensor(self.c_l0.next_write(), layout=c_layout, data_format="nz")
        for k_idx in cannbotdsl.range(0, k_total // CUBE_BK):
            mem_copy(
                self.a_l1.next_write(),
                tile_slice(a_gm, (bm, CUBE_BK), (m_tile, k_idx)),
                options=copy_options(l2_cache_ctl=self.l2_hint),
            )
            mem_copy(self.a_l0.next_write(), self.a_l1.next_read())
            mem_copy(
                from_tensor(self.b_l1.next_write(), layout=b_layout, data_format="nz"),
                tile_slice(weight, (width, CUBE_BK), (n_off // width, k_idx)),
            )
            mem_copy(
                from_tensor(self.b_l0.next_write(), layout=b_layout, data_format="nz"),
                from_tensor(self.b_l1.next_read(), layout=b_layout, data_format="nz"),
            )
            matmul(
                c_view,
                self.a_l0.next_read(),
                from_tensor(self.b_l0.next_read(), layout=b_layout, data_format="nz"),
                init=k_idx == 0,
            )
        row = m_tile * bm
        mem_copy(
            out_gm[row : row + bm, n_off : n_off + width],
            from_tensor(self.c_l0.next_read(), layout=c_layout, data_format="nz"),
        )

    @jit
    def project_owner(
        self, a_gm, weight, out_gm, k_total, n_total, m_tiles, block, blocks, tokens
    ):
        n_tiles = (n_total + CUBE_BN - 1) // CUBE_BN
        if a_gm.shape[0] < self.bm or (
            self.bm == 128 and (tokens < self.bm or 2 * n_tiles <= blocks)
        ):
            self.project_window(
                a_gm,
                weight,
                out_gm,
                tokens,
                k_total,
                n_total,
                CUBE_BN,
                1,
                False,
                True,
                block,
                blocks,
            )
        else:
            self.project_tiles(
                a_gm, weight, out_gm, k_total, n_total, n_tiles, m_tiles, block, blocks
            )

    @jit
    def project_tiles(
        self, a_gm, weight, out_gm, k_total, n_total, n_tiles, m_tiles, block, blocks
    ):
        for task in cannbotdsl.range(block, n_tiles * m_tiles, blocks):
            n_idx = task % n_tiles
            m_tile = task // n_tiles
            n_off = n_idx * CUBE_BN
            if n_off + CUBE_BN <= n_total:
                self.project_tile(a_gm, weight, out_gm, k_total, n_off, CUBE_BN, m_tile)
            elif n_total - n_off == 64:
                self.project_tile(a_gm, weight, out_gm, k_total, n_off, 64, m_tile)
            else:
                self.project_tile(a_gm, weight, out_gm, k_total, n_off, 32, m_tile)


@jit
def _nz_head_tile(source, rows, columns, row_tile, column_tile, valid_rows):
    # Select the origin at the parent NZ pitch before narrowing the logical M.
    tile = tile_slice(source, (rows, columns), (row_tile, column_tile))
    return from_tensor(
        tile,
        layout=make_layout((valid_rows, columns)),
        physical_layout=source.physical_layout,
    )


@jit
def _store_head_rows(dst, src, rows, width):
    # A tile indexed by a runtime head can give both extents dynamic types.
    # The head width is exact; only the final token count can be short.
    shape = (rows, width)
    gm = from_tensor(dst, layout=make_layout(shape, stride=(dst.stride[0], 1)))
    ub = from_tensor(src, layout=make_layout(shape, stride=(src.stride[0], 1)))
    mem_copy(gm, ub)


class HeadOutput:
    """Consume the paired cube's MM3 tail and MM4 result on the same vector core."""

    def __init__(
        self,
        rows,
        table_rows,
        dr,
        rotate,
        quantize,
        hif8,
        raw_depth=1,
        checkpoint=False,
        replay=False,
    ):
        self.rows = rows
        self.dr = dr
        self.rotate = rotate
        self.quantize = quantize
        self.hif8 = hif8
        self.checkpoint = checkpoint
        self.replay = replay
        self.local_fp = quantize or hif8
        self.width = KV_LORA + dr
        if dr:
            self.raw = RingBuffer(
                MemLoc.UB, dtypes.bfloat16, make_layout((rows, dr)), depth=raw_depth
            )
            if rotate:
                self.sin = Buffer(
                    MemLoc.UB, dtypes.bfloat16, make_layout((table_rows, dr))
                )
                self.cos = Buffer(
                    MemLoc.UB, dtypes.bfloat16, make_layout((table_rows, dr))
                )
            if not self.local_fp:
                self.tail = RingBuffer(
                    MemLoc.UB, dtypes.bfloat16, make_layout((rows, dr)), depth=1
                )
        if self.local_fp:
            self.fp32 = RingBuffer(
                MemLoc.UB, dtypes.float32, make_layout((rows, self.width)), depth=1
            )
        if quantize or replay:
            dtype = dtypes.uint8 if replay else dtypes.float8_e4m3fn
            self.payload = RingBuffer(
                MemLoc.UB, dtype, make_layout((rows, self.width)), depth=1
            )
        if hif8 and not replay:
            self.maximum = Buffer(
                MemLoc.UB, dtypes.float32, make_layout((1, SCALE_ROW_FLOATS))
            )
        if quantize:
            self.scales = RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((rows, SCALE_ROW_FLOATS)),
                depth=1,
            )
        if replay:
            self.hif8_scale = Buffer(
                MemLoc.UB, dtypes.float32, make_layout((1, SCALE_ROW_FLOATS))
            )

    @jit
    def load_tables(self, sin, cos, start, valid):
        mem_copy(self.sin[:valid, None], sin[start : start + valid, None])
        mem_copy(self.cos[:valid, None], cos[start : start + valid, None])

    @jit
    def write_tail(self, raw, dst, valid, table_start, interleave):
        mask = full_mask()
        half = update_mask(HALF, elem_bits=32)[0]
        upper = vadds(varange(0, dtypes.uint32), HALF, mask=mask)
        for row in cannbotdsl.range(0, valid):
            off = row * self.dr
            x = vcast(
                vload_unpack(raw, off, unpack_mode=UnpackMode.B16_TO_B32),
                dtypes.float32,
                mask=mask,
            )
            dst_off = row * self.width + KV_LORA if const_expr(self.local_fp) else off
            if const_expr(self.rotate):
                tbl = table_start * self.dr + off
                sn = vcast(
                    vload_unpack(self.sin, tbl, unpack_mode=UnpackMode.B16_TO_B32),
                    dtypes.float32,
                    mask=mask,
                )
                cs = vcast(
                    vload_unpack(self.cos, tbl, unpack_mode=UnpackMode.B16_TO_B32),
                    dtypes.float32,
                    mask=mask,
                )
                if const_expr(interleave):
                    first, second = vdeinterleave(x, x)
                else:
                    first = x
                    second = vgather_reg(x, upper)
                low = vsub(
                    vmul(first, cs, mask=half), vmul(second, sn, mask=half), mask=half
                )
                high = vadd(
                    vmul(second, vgather_reg(cs, upper), mask=half),
                    vmul(first, vgather_reg(sn, upper), mask=half),
                    mask=half,
                )
                if const_expr(self.local_fp):
                    vstore(dst, dst_off, low, half)
                    vstore(dst, dst_off + HALF, high, half)
                else:
                    low_bf16 = vcast(
                        low, dtypes.bfloat16, mask=half, rounding=RoundingMode.RN
                    )
                    high_bf16 = vcast(
                        high, dtypes.bfloat16, mask=half, rounding=RoundingMode.RN
                    )
                    vstore_pack(
                        dst, dst_off, low_bf16, half, pack_mode=PackMode.B32_TO_B16
                    )
                    vstore_pack(
                        dst,
                        dst_off + HALF,
                        high_bf16,
                        half,
                        pack_mode=PackMode.B32_TO_B16,
                    )
            elif const_expr(self.local_fp):
                vstore(dst, dst_off, x, mask)

    @jit
    def finish(self, q_acc, dst, scales, valid, table_start, rope_mode):
        result = None
        projected = _nz_head_tile(q_acc, self.rows, KV_LORA, 0, 0, valid)
        if const_expr(self.local_fp):
            fp = self.fp32.next_write()
            mem_copy(fp[:valid, :KV_LORA], projected)
            result = self.fp32.next_read()
        else:
            mem_copy(dst[:valid, :KV_LORA], projected)
        if const_expr(self.dr):
            raw = self.raw.next_read()
            tail = result if const_expr(self.local_fp) else self.tail.next_write()
            # Give the sync planner one Vector consumer for the raw tail in either layout.
            with vf(mode="simd"):
                if const_expr(self.rotate):
                    if rope_mode == 1:
                        self.write_tail(raw, tail, valid, table_start, True)
                    else:
                        self.write_tail(raw, tail, valid, table_start, False)
                else:
                    self.write_tail(raw, tail, valid, table_start, False)
                vmem_bar(mode="vst_vld")
            if const_expr(not self.local_fp):
                _store_head_rows(
                    dst[None, KV_LORA : self.width],
                    self.tail.next_read(),
                    valid,
                    self.dr,
                )
        if const_expr(self.quantize):
            payload = self.payload.next_write()
            scale_values = self.scales.next_write()
            with vf(mode="simd"):
                for row in cannbotdsl.range(0, valid):
                    _encode_fp32_q_row(result, payload, scale_values, row, self.width)
                vmem_bar(mode="vst_vld")
            _store_head_rows(dst, self.payload.next_read(), valid, self.width)
            scale_rows = self.scales.next_read()
            # The 2-D copy keeps independent UB/GM row pitches and writes one
            # FP32 per row, including odd-head GM strides. No padded neighbor
            # scale belongs to this producer.
            _store_head_rows(scales, scale_rows, valid, 1)
        elif const_expr(self.hif8 and not self.replay):
            with vf(mode="simd"):
                one = update_mask(1, elem_bits=32)[0]
                peak = _merge_amax(
                    vload_broadcast(self.maximum, 0),
                    _q_tile_amax(result, 0, valid * self.width),
                    one,
                )
                vstore_first(self.maximum, 0, peak)
                vmem_bar(mode="vst_vld")
            if const_expr(not self.checkpoint):
                _store_head_rows(dst, result, valid, self.width)
        elif const_expr(self.replay):
            payload = self.payload.next_write()
            with vf(mode="simd"):
                denom = vload_broadcast(self.hif8_scale, 1)
                gain = vload_broadcast(self.hif8_scale, 2)
                for row in cannbotdsl.range(0, valid):
                    _encode_hif8_row(
                        result, payload, row * self.width, self.width, denom, gain
                    )
                vmem_bar(mode="vst_vld")
            _store_head_rows(dst, self.payload.next_read(), valid, self.width)


def _wide_head_l1_plan(rows, nope, width):
    # Two streaming A/B slots, one NoPE result and the complete WKB slab.
    panel_elements = rows * CUBE_BK
    base = 2 * panel_elements + 2 * width * CUBE_BK + rows * nope + nope * KV_LORA
    free_panels = max(0, L1_BYTES // ITEM_A16 - base) // panel_elements
    prefix_panels = min(Q_LORA_MAX // CUBE_BK, free_panels)
    return prefix_panels, (base + prefix_panels * panel_elements) * ITEM_A16


def _head_qb_panel_k(bm, nope, bf16_mode):
    """Widen resident-QR WQB loads only when the physical L1 buffers fit."""
    if not bf16_mode or nope != 128 or bm > 64:
        return CUBE_BK
    rows = (bm + CUBE_M_ALIGNMENT - 1) // CUBE_M_ALIGNMENT * CUBE_M_ALIGNMENT
    panel_k = 2 * CUBE_BK
    # Resident QR, two WQB slots, NoPE and the existing K64 WKB slot.
    # In this D128 domain each object is already a multiple of 512 bytes.
    elements = rows * (Q_LORA_MAX + nope) + 2 * (nope + 64) * panel_k + BKW * KV_LORA
    return panel_k if elements * ITEM_A16 <= L1_BYTES else CUBE_BK


def _head_wkb_columns(bm, nope, bf16_mode):
    bf16_d128 = bf16_mode and nope == 128
    if nope == 192 or (bf16_d128 and bm <= 64):
        return KV_LORA
    return 2 * CUBE_BK if bf16_d128 else CUBE_BK


class HeadProjection:
    """Keep one head's BF16 QB result in L1 for the following WKB matmul."""

    def __init__(
        self,
        bm,
        nope,
        rotate,
        quantize,
        hif8,
        bf16_mode=False,
        q_lora=0,
        compact_tail=False,
        compact_b0=False,
        checkpoint=False,
        replay=False,
    ):
        self.qb_rows = bm
        self.bm = min(bm, 64)
        self.wide_m = bm > 64
        self.compact_tail = (
            compact_tail and bm == 128 and bf16_mode and nope == 128 and not rotate
        )
        self.nope = nope
        self.rope = 0 if nope == 256 else 64
        self.width = nope + self.rope
        self.qb_panel_k = _head_qb_panel_k(bm, nope, bf16_mode)
        # NZ supplies a static reduction. ND passes zero and checks its final panel at runtime.
        self.qb_weight_nz = q_lora > 0
        self.full_qb_panels = self.qb_weight_nz and q_lora % self.qb_panel_k == 0
        # Derive BF16 mode from the Cache dtype, not the local-Q quantize flag.
        self.wkb_columns = _head_wkb_columns(bm, nope, bf16_mode)
        rows = (bm + CUBE_M_ALIGNMENT - 1) // CUBE_M_ALIGNMENT * CUBE_M_ALIGNMENT
        # Keep the MM3 panel choice unchanged; only add a WKB slot if both
        # generations fit alongside resident QR, NoPE and the two WQB slots.
        prefetch_l1 = (
            rows * (Q_LORA_MAX + nope)
            + 2 * self.width * self.qb_panel_k
            + 2 * BKW * KV_LORA
        )
        self.wkb_prefetch = (
            bf16_mode
            and nope == 128
            and 8 <= bm <= 32
            and prefetch_l1 * ITEM_A16 <= L1_BYTES
        )
        # Keep the L1 panels, but use smaller L0 operands to fit two B0 slots.
        # MM3 N192 x K64 and MM4 N256 x K64 share two 32 KiB backings.
        double_b0 = (compact_b0 and self.compact_tail) or (
            self.wkb_prefetch and self.qb_panel_k > CUBE_BK
        )
        self.qb_l0_k = BKW if double_b0 else CUBE_BK
        if self.qb_l0_k == BKW:
            self.wkb_columns = 2 * CUBE_BK
        # A third WQB generation lets MTE2 request p+2 before MTE1 has
        # finished reading p. Include both WKB generations in the L1 budget.
        self.qb_depth = (
            3
            if self.wkb_prefetch
            and self.qb_panel_k > CUBE_BK
            and (prefetch_l1 + self.width * self.qb_panel_k) * ITEM_A16 <= L1_BYTES
            else 2
        )
        # NZ has a static Ql. Keep one compact M16 QR in L0A across heads
        # only when it fits alongside the unchanged MM4 A0 double buffer.
        self.qr_l0_resident = (
            bf16_mode
            and nope == 128
            and 8 <= bm <= 16
            and q_lora > 0
            and rows * (q_lora + 2 * CUBE_BK) * ITEM_A16 <= L0A_BYTES
        )
        self.prefix_capacity = 0
        self.quantize = quantize
        self.hif8 = hif8
        self.replay = replay
        self.local_fp = quantize or hif8
        self.vector_tail = rotate and self.rope != 0
        if self.local_fp or self.vector_tail:
            # Only the BF16 small-M RoPE handoff gains a second generation.
            # Keep output/payload/scale slots and all head owners unchanged.
            raw_depth = (
                2
                if bf16_mode
                and not self.local_fp
                and self.vector_tail
                and 8 <= bm <= 32
                else 1
            )
            self.output = HeadOutput(
                self.bm,
                bm,
                self.rope,
                self.vector_tail,
                quantize,
                hif8,
                raw_depth,
                checkpoint,
                replay,
            )
        if not replay:
            if self.wide_m:
                self.prefix_capacity, l1_bytes = _wide_head_l1_plan(
                    bm, nope, self.width
                )
                prefix_rows = bm
                if compact_b0 and self.compact_tail:
                    saving = (
                        (bm - COMPACT_HEAD_ROWS)
                        * self.prefix_capacity
                        * CUBE_BK
                        * ITEM_A16
                    )
                    if (
                        l1_bytes - saving + self.width * self.qb_panel_k * ITEM_A16
                        <= L1_BYTES
                    ):
                        prefix_rows = COMPACT_HEAD_ROWS
                        self.qb_depth = 3
                if self.prefix_capacity:
                    self.a_prefix = Buffer(
                        MemLoc.L1,
                        dtypes.bfloat16,
                        make_layout((prefix_rows, self.prefix_capacity * CUBE_BK)),
                        data_format="nz",
                    )
                self.a_panel = RingBuffer(
                    MemLoc.L1,
                    dtypes.bfloat16,
                    make_layout((bm, CUBE_BK)),
                    depth=2,
                    data_format="nz",
                )
            else:
                self.activation = Buffer(
                    MemLoc.L1,
                    dtypes.bfloat16,
                    make_layout((bm, Q_LORA_MAX)),
                    data_format="nz",
                )
            qb_shape = (
                (self.qb_panel_k, self.width)
                if self.qb_weight_nz
                else (self.width, self.qb_panel_k)
            )
            self.qb_weight = RingBuffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout(qb_shape),
                depth=self.qb_depth,
                data_format="nz",
            )
            self.qb_acc = Buffer(
                MemLoc.L0C, dtypes.float32, make_layout((bm, self.width))
            )
        self.nope_l1 = Buffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((bm, nope)), data_format="nz"
        )
        self.wkb_weight = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((nope if self.wide_m else BKW, KV_LORA)),
            depth=2 if self.wkb_prefetch else 1,
            data_format="nz",
        )
        self.a_l0 = RingBuffer(
            MemLoc.L0A, dtypes.bfloat16, make_layout((bm, CUBE_BK)), depth=2
        )
        if self.qr_l0_resident:
            self.qr_l0 = Buffer(MemLoc.L0A, dtypes.bfloat16, make_layout((bm, q_lora)))
        self.b_l0 = RingBuffer(
            MemLoc.L0B,
            dtypes.bfloat16,
            make_layout(
                (max(self.width, self.wkb_columns * BKW // self.qb_l0_k), self.qb_l0_k)
            ),
            depth=2 if self.qb_l0_k == BKW else 1,
        )
        q_rows = COMPACT_HEAD_ROWS if self.compact_tail else self.bm
        if self.compact_tail:
            assert (bm * self.width + q_rows * KV_LORA) * ITEM_F32 <= L0C_BYTES
        self.q_acc = Buffer(MemLoc.L0C, dtypes.float32, make_layout((q_rows, KV_LORA)))

    @jit
    def run(
        self,
        qa,
        wqb,
        wkb2d,
        q2d,
        scales,
        sin,
        cos,
        rope_mode,
        heads,
        block,
        blocks,
        qb_checkpoint=None,
        preload_wqb_before_qr=False,
        partials=None,
        first_window=True,
        windowed=False,
    ):
        reduction = qa.shape[1]
        tokens = q2d.shape[0]
        if const_expr(preload_wqb_before_qr):
            if block < heads:
                self.load_qb_weight(wqb, block, 0)
            cube_sync_block_wait(PIPE.S, COMPACT_QR_READY_FLAG, mode=2)
            cube_sync_all()
        slot = None
        if const_expr(self.hif8):
            slot = tile_slice(partials.view((partials.shape[0], 1)), (1, 1), (block, 0))
            if first_window:
                with vf(mode="simd"):
                    vstore_first(
                        self.output.maximum,
                        0,
                        vdups(0.0, dtypes.float32, mask=full_mask()),
                    )
                    vmem_bar(mode="vst_vld")
            else:
                mem_copy(self.output.maximum[None, :1], slot)
        if block < heads:
            if const_expr(self.vector_tail):
                self.output.load_tables(sin, cos, 0, tokens)
            prefix_panels = 0
            if const_expr(self.prefix_capacity > 0):
                if block + blocks < heads:
                    prefix_panels = min(self.prefix_capacity, reduction // CUBE_BK)
                    prefix_k = prefix_panels * CUBE_BK
                    mem_copy(
                        self.a_prefix[:tokens, :prefix_k],
                        qa[:tokens, :prefix_k],
                        options=copy_options(l2_cache_ctl=L2_LOAD_LAST_VICTIM),
                    )
            if const_expr(not self.wide_m):
                mem_copy(
                    self.activation[:tokens, :reduction],
                    qa[:tokens, None],
                    options=copy_options(l2_cache_ctl=L2_LOAD_LAST_VICTIM),
                )
            if const_expr(self.qr_l0_resident):
                mem_copy(
                    self.qr_l0[:tokens, None], self.activation[:tokens, :reduction]
                )
            if const_expr(preload_wqb_before_qr):
                for head in cannbotdsl.range(block, heads, blocks):
                    self.head(
                        qa,
                        wqb,
                        wkb2d,
                        q2d,
                        scales,
                        rope_mode,
                        head,
                        reduction,
                        tokens,
                        prefix_panels,
                        COMPACT_HEAD_ROWS,
                        wqb0_preloaded=head == block,
                    )
            elif const_expr(self.wide_m and (not self.quantize or windowed)):
                # Choose once per window; full windows keep the original head
                # loop. A single M128 FP8 window always has 65..128 tokens
                # and can use the default loop without tracing three short tails.
                if tokens <= 16:
                    for head in cannbotdsl.range(block, heads, blocks):
                        self.head(
                            qa,
                            wqb,
                            wkb2d,
                            q2d,
                            scales,
                            rope_mode,
                            head,
                            reduction,
                            tokens,
                            prefix_panels,
                            16,
                            qb_checkpoint=qb_checkpoint,
                        )
                elif tokens <= 32:
                    for head in cannbotdsl.range(block, heads, blocks):
                        self.head(
                            qa,
                            wqb,
                            wkb2d,
                            q2d,
                            scales,
                            rope_mode,
                            head,
                            reduction,
                            tokens,
                            prefix_panels,
                            32,
                            qb_checkpoint=qb_checkpoint,
                        )
                elif tokens <= 64:
                    for head in cannbotdsl.range(block, heads, blocks):
                        self.head(
                            qa,
                            wqb,
                            wkb2d,
                            q2d,
                            scales,
                            rope_mode,
                            head,
                            reduction,
                            tokens,
                            prefix_panels,
                            64,
                            qb_checkpoint=qb_checkpoint,
                        )
                elif (
                    tokens <= COMPACT_HEAD_ROWS
                    if const_expr(self.compact_tail)
                    else False
                ):
                    for head in cannbotdsl.range(block, heads, blocks):
                        self.head(
                            qa,
                            wqb,
                            wkb2d,
                            q2d,
                            scales,
                            rope_mode,
                            head,
                            reduction,
                            tokens,
                            prefix_panels,
                            COMPACT_HEAD_ROWS,
                            qb_checkpoint=qb_checkpoint,
                        )
                else:
                    for head in cannbotdsl.range(block, heads, blocks):
                        self.head(
                            qa,
                            wqb,
                            wkb2d,
                            q2d,
                            scales,
                            rope_mode,
                            head,
                            reduction,
                            tokens,
                            prefix_panels,
                            qb_checkpoint=qb_checkpoint,
                        )
            elif const_expr(self.wkb_prefetch and self.qb_panel_k > CUBE_BK):
                # The first head starts the ring; each MM4 produces the next
                # head's first panel after enqueueing its own WKB loads.
                self.load_qb_weight(wqb, block, 0)
                for head in cannbotdsl.range(block, heads, blocks):
                    self.head(
                        qa,
                        wqb,
                        wkb2d,
                        q2d,
                        scales,
                        rope_mode,
                        head,
                        reduction,
                        tokens,
                        prefix_panels,
                        qb_preloaded=True,
                        next_head=head + blocks,
                        heads=heads,
                    )
            else:
                for head in cannbotdsl.range(block, heads, blocks):
                    self.head(
                        qa,
                        wqb,
                        wkb2d,
                        q2d,
                        scales,
                        rope_mode,
                        head,
                        reduction,
                        tokens,
                        prefix_panels,
                    )
        if const_expr(self.hif8):
            mem_copy(slot, self.output.maximum[None, :1])

    @jit
    def load_qb_weight(self, wqb, head, panel):
        slot = self.qb_weight.next_write()
        options = copy_options(l2_cache_ctl=L2_LOAD_NOTALLOC_KEEP)
        if const_expr(self.qb_panel_k > CUBE_BK):
            reduction = wqb.shape[0 if const_expr(self.qb_weight_nz) else 1]
            if (
                const_expr(self.full_qb_panels)
                or (panel + 1) * self.qb_panel_k <= reduction
            ):
                _load_projection_weight(
                    slot,
                    wqb,
                    self.width,
                    self.qb_panel_k,
                    head,
                    panel,
                    self.qb_weight_nz,
                    options=options,
                )
            else:
                # Ql can end after just one K128 tile of a K256 panel.
                # Retain the parent NZ pitch; the unwritten half is never read.
                tail_shape = (
                    (CUBE_BK, self.width)
                    if const_expr(self.qb_weight_nz)
                    else (self.width, CUBE_BK)
                )
                _load_projection_weight(
                    tile_slice(slot, tail_shape, (0, 0)),
                    wqb,
                    self.width,
                    CUBE_BK,
                    head,
                    2 * panel,
                    self.qb_weight_nz,
                    options=options,
                )
        else:
            _load_projection_weight(
                slot,
                wqb,
                self.width,
                CUBE_BK,
                head,
                panel,
                self.qb_weight_nz,
                options=options,
            )

    @jit
    def load_qb_activation(self, qa, panel, tokens):
        source = tile_slice(qa, (self.qb_rows, CUBE_BK), (0, panel))
        mem_copy(
            self.a_panel.next_write()[:tokens, None],
            source[:tokens, None],
            options=copy_options(l2_cache_ctl=L2_LOAD_LAST_VICTIM),
        )

    @jit
    def load_qb_panel(self, qa, wqb, head, panel, tokens):
        if const_expr(self.wide_m):
            self.load_qb_activation(qa, panel, tokens)
        self.load_qb_weight(wqb, head, panel)

    @jit
    def multiply_qb_panel(self, activation, weight, first, cube_rows=0, k=0):
        if const_expr(not self.qr_l0_resident):
            if const_expr(cube_rows != 0):
                # L1 retains its parent pitch. MMAD has no independent L0 M-pitch,
                # so its operands/accumulator must use compact tail layouts.
                mem_copy(
                    from_tensor(
                        self.a_l0.next_write(),
                        layout=make_layout((cube_rows, self.qb_l0_k)),
                        data_format="nz",
                    ),
                    _nz_head_tile(activation, cube_rows, self.qb_l0_k, 0, 0, cube_rows),
                )
            elif const_expr(self.qb_l0_k != CUBE_BK):
                mem_copy(
                    from_tensor(
                        self.a_l0.next_write(),
                        layout=make_layout((self.qb_rows, self.qb_l0_k)),
                        data_format="nz",
                    ),
                    activation,
                )
            else:
                mem_copy(self.a_l0.next_write(), activation)
        b_layout = make_layout((self.width, self.qb_l0_k))
        mem_copy(
            from_tensor(self.b_l0.next_write(), layout=b_layout, data_format="nz"),
            weight,
        )
        if const_expr(cube_rows != 0):
            matmul(
                from_tensor(
                    self.qb_acc,
                    layout=make_layout((cube_rows, self.width)),
                    data_format="nz",
                ),
                from_tensor(
                    self.a_l0.next_read(),
                    layout=make_layout((cube_rows, self.qb_l0_k)),
                    data_format="nz",
                ),
                from_tensor(self.b_l0.next_read(), layout=b_layout, data_format="nz"),
                init=first,
            )
        else:
            # A K slice of one physical M16 block is contiguous in L0A.
            # Use an absolute K offset; L1's parent layout is not reused here.
            a = (
                from_tensor(
                    self.qr_l0,
                    layout=make_layout((self.qb_rows, self.qb_l0_k)),
                    offset=k * self.qb_l0_k * CUBE_M_ALIGNMENT * ITEM_A16,
                    data_format="nz",
                )
                if const_expr(self.qr_l0_resident)
                else self.a_l0.next_read()
            )
            if const_expr(not self.qr_l0_resident and self.qb_l0_k != CUBE_BK):
                a = from_tensor(
                    a,
                    layout=make_layout((self.qb_rows, self.qb_l0_k)),
                    data_format="nz",
                )
            matmul(
                self.qb_acc,
                a,
                from_tensor(self.b_l0.next_read(), layout=b_layout, data_format="nz"),
                init=first,
            )

    @jit
    def multiply_wide_qb_panel(self, activation, weight, first, cube_rows):
        # Each L1 panel is read once; its two L0B writes advance different slots.
        for inner in range_constexpr(CUBE_BK // BKW):
            self.multiply_qb_panel(
                tile_slice(activation, (self.qb_rows, BKW), (0, inner)),
                tile_slice(weight, (self.width, BKW), (0, inner)),
                first and inner == 0,
                cube_rows,
            )

    @jit
    def project_wide_qb_three_slots(
        self,
        qa,
        wqb,
        head,
        tokens,
        panels,
        prefix_panels,
        cube_rows,
        wqb0_preloaded=False,
    ):
        if prefix_panels == 0:
            self.load_qb_activation(qa, 0, tokens)
        if not wqb0_preloaded:
            self.load_qb_weight(wqb, head, 0)
        if panels > 1:
            self.load_qb_weight(wqb, head, 1)
        for k in cannbotdsl.range(0, panels):
            if k + 1 < panels and k + 1 >= prefix_panels:
                self.load_qb_activation(qa, k + 1, tokens)
            # Carry the WQB lookahead across the resident-to-streamed QR boundary.
            if k + 2 < panels:
                self.load_qb_weight(wqb, head, k + 2)
            weight = _weight_operand(self.qb_weight.next_read(), self.qb_weight_nz)
            if k < prefix_panels:
                activation = tile_slice(
                    self.a_prefix, (self.a_prefix.shape[0], CUBE_BK), (0, k)
                )
                self.multiply_wide_qb_panel(activation, weight, k == 0, cube_rows)
            else:
                self.multiply_wide_qb_panel(
                    self.a_panel.next_read(), weight, k == 0, cube_rows
                )

    @jit
    def head(
        self,
        qa,
        wqb,
        wkb2d,
        q2d,
        scales,
        rope_mode,
        head,
        reduction,
        tokens,
        prefix_panels,
        cube_rows=0,
        qb_preloaded=False,
        next_head=0,
        heads=0,
        qb_checkpoint=None,
        wqb0_preloaded=False,
    ):
        qb_result = (
            from_tensor(
                self.qb_acc,
                layout=make_layout((cube_rows, self.width)),
                data_format="nz",
            )
            if const_expr(cube_rows != 0)
            else self.qb_acc
        )
        if const_expr(self.qb_panel_k > CUBE_BK):
            panels = reduction // self.qb_l0_k
            panel_steps = self.qb_panel_k // self.qb_l0_k
            load_panels = (panels + panel_steps - 1) // panel_steps
            if const_expr(not qb_preloaded):
                self.load_qb_weight(wqb, head, 0)
            if const_expr(self.qb_depth == 3):
                # Panel 0 may already belong to this head in the ring. Only
                # add panel 1 here; do not reset cursors across heads.
                if load_panels > 1:
                    self.load_qb_weight(wqb, head, 1)
            for panel in cannbotdsl.range(0, load_panels):
                if panel + (self.qb_depth - 1) < load_panels:
                    self.load_qb_weight(wqb, head, panel + (self.qb_depth - 1))
                weight = _weight_operand(self.qb_weight.next_read(), self.qb_weight_nz)
                for inner in range_constexpr(self.qb_panel_k // self.qb_l0_k):
                    k = panel_steps * panel + inner
                    if const_expr(self.full_qb_panels) or k < panels:
                        self.multiply_qb_panel(
                            tile_slice(
                                self.activation, (self.qb_rows, self.qb_l0_k), (0, k)
                            ),
                            tile_slice(weight, (self.width, self.qb_l0_k), (0, inner)),
                            k == 0,
                            k=k,
                        )
        elif const_expr(self.wide_m and self.qb_depth == 3):
            self.project_wide_qb_three_slots(
                qa,
                wqb,
                head,
                tokens,
                reduction // CUBE_BK,
                prefix_panels,
                cube_rows,
                wqb0_preloaded,
            )
        else:
            panels = reduction // CUBE_BK
            if const_expr(self.prefix_capacity > 0):
                if prefix_panels > 0:
                    self.load_qb_weight(wqb, head, 0)
                    for k in cannbotdsl.range(0, prefix_panels):
                        if k + 1 < prefix_panels:
                            self.load_qb_weight(wqb, head, k + 1)
                        activation = tile_slice(
                            self.a_prefix, (self.qb_rows, CUBE_BK), (0, k)
                        )
                        weight = _weight_operand(
                            self.qb_weight.next_read(), self.qb_weight_nz
                        )
                        if const_expr(self.qb_l0_k == BKW):
                            self.multiply_wide_qb_panel(
                                activation, weight, k == 0, cube_rows
                            )
                        else:
                            self.multiply_qb_panel(
                                activation, weight, k == 0, cube_rows
                            )
            if prefix_panels < panels:
                self.load_qb_panel(qa, wqb, head, prefix_panels, tokens)
            for k in cannbotdsl.range(prefix_panels, panels):
                if k + 1 < panels:
                    self.load_qb_panel(qa, wqb, head, k + 1, tokens)
                if const_expr(self.wide_m):
                    activation = self.a_panel.next_read()
                    weight = _weight_operand(
                        self.qb_weight.next_read(), self.qb_weight_nz
                    )
                    if const_expr(self.qb_l0_k == BKW):
                        self.multiply_wide_qb_panel(
                            activation, weight, k == 0, cube_rows
                        )
                    else:
                        self.multiply_qb_panel(activation, weight, k == 0, cube_rows)
                else:
                    self.multiply_qb_panel(
                        tile_slice(self.activation, (self.qb_rows, CUBE_BK), (0, k)),
                        _weight_operand(self.qb_weight.next_read(), self.qb_weight_nz),
                        k == 0,
                        cube_rows,
                        k=k,
                    )

        # Fixpipe performs the same FP32 -> BF16 rounding as the staged QB store.
        if const_expr(cube_rows != 0):
            mem_copy(
                _nz_head_tile(self.nope_l1, cube_rows, self.nope, 0, 0, cube_rows),
                _nz_head_tile(qb_result, cube_rows, self.nope, 0, 0, cube_rows),
            )
        else:
            mem_copy(self.nope_l1, self.qb_acc[None, : self.nope])
        # Keep the BF16 QB values that feed WKB and RoPE for the second pass.
        if const_expr(qb_checkpoint is not None):
            saved = tile_slice(qb_checkpoint, (self.qb_rows, self.width), (0, head))
            layout = make_layout((tokens, self.width), stride=(saved.stride[0], 1))
            mem_copy(from_tensor(saved, layout=layout), qb_result[:tokens, None])
        full_weight = None
        if const_expr(self.wide_m):
            # Both M64 epilogues consume the same WKB slab loaded for the M128 QB result.
            mem_copy(
                self.wkb_weight.next_write(),
                tile_slice(wkb2d, (self.nope, KV_LORA), (head, 0)),
                options=copy_options(l2_cache_ctl=L2_LOAD_NOTALLOC_KEEP),
            )
            full_weight = self.wkb_weight.next_read()
        output_rows = min(cube_rows, self.bm) if const_expr(cube_rows != 0) else self.bm
        next_wqb = wqb if const_expr(qb_preloaded) else None
        if const_expr(not self.wide_m):
            # These profiles have 1 <= tokens <= self.bm, including a partially filled tile.
            self.project_nope(
                wkb2d,
                full_weight,
                q2d,
                scales,
                rope_mode,
                0,
                head,
                tokens,
                output_rows,
                qb_result,
                next_wqb,
                next_head,
                heads,
            )
        elif const_expr(cube_rows == COMPACT_HEAD_ROWS):
            # One M80 tile shares each WKB L0B load across all live rows.
            self.project_nope(
                wkb2d,
                full_weight,
                q2d,
                scales,
                rope_mode,
                0,
                head,
                tokens,
                cube_rows,
                qb_result,
            )
        else:
            for tile in cannbotdsl.range(0, (tokens + output_rows - 1) // output_rows):
                valid = min(output_rows, tokens - tile * output_rows)
                self.project_nope(
                    wkb2d,
                    full_weight,
                    q2d,
                    scales,
                    rope_mode,
                    tile,
                    head,
                    valid,
                    output_rows,
                    qb_result,
                    next_wqb,
                    next_head,
                    heads,
                )

    @jit
    def replay_checkpoint(
        self,
        qb_checkpoint,
        wkb2d,
        q2d,
        sin,
        cos,
        scale,
        rope_mode,
        heads,
        block,
        blocks,
        window_rows,
    ):
        if block < heads:
            mem_copy(self.output.hif8_scale, scale)
            total_tokens = q2d.shape[0]
            # All replay windows use the same global scale. Keep one WKB slab
            # in L1 across this head's windows.
            for head in cannbotdsl.range(block, heads, blocks):
                mem_copy(
                    self.wkb_weight.next_write(),
                    tile_slice(wkb2d, (self.nope, KV_LORA), (head, 0)),
                    options=copy_options(l2_cache_ctl=L2_LOAD_NOTALLOC_KEEP),
                )
                weight = self.wkb_weight.next_read()
                for start in cannbotdsl.range(0, total_tokens, window_rows):
                    end = min(start + window_rows, total_tokens)
                    tokens = end - start
                    saved = qb_checkpoint[start:end, None]
                    q_window = q2d[start:end, None]
                    if const_expr(self.vector_tail):
                        self.output.load_tables(sin, cos, start, tokens)
                    src = tile_slice(saved, (self.qb_rows, self.width), (0, head))
                    layout = make_layout((tokens, self.nope), stride=(src.stride[0], 1))
                    mem_copy(
                        self.nope_l1[:tokens, None], from_tensor(src, layout=layout)
                    )
                    # Replay the original wide-M path's live-row tile sizes.
                    if tokens <= 16:
                        self.replay_tiles(
                            saved, wkb2d, weight, q_window, rope_mode, head, tokens, 16
                        )
                    elif tokens <= 32:
                        self.replay_tiles(
                            saved, wkb2d, weight, q_window, rope_mode, head, tokens, 32
                        )
                    else:
                        self.replay_tiles(
                            saved, wkb2d, weight, q_window, rope_mode, head, tokens, 64
                        )

    @jit
    def replay_tiles(
        self, qb_checkpoint, wkb2d, weight, q2d, rope_mode, head, tokens, rows
    ):
        for tile in cannbotdsl.range(0, (tokens + rows - 1) // rows):
            valid = min(rows, tokens - tile * rows)
            self.project_nope(
                wkb2d,
                weight,
                q2d,
                None,
                rope_mode,
                tile,
                head,
                valid,
                rows,
                qb_checkpoint=qb_checkpoint,
            )

    @jit
    def load_wkb_weight(self, wkb2d, head, k):
        mem_copy(
            self.wkb_weight.next_write(),
            tile_slice(wkb2d, (BKW, KV_LORA), (head * (self.nope // BKW) + k, 0)),
            options=copy_options(l2_cache_ctl=L2_LOAD_NOTALLOC_KEEP),
        )

    @jit
    def project_nope(
        self,
        wkb2d,
        full_weight,
        q2d,
        scales,
        rope_mode,
        tile,
        head,
        valid,
        output_rows=0,
        qb_result=None,
        wqb=None,
        next_head=0,
        heads=0,
        qb_checkpoint=None,
    ):
        rows = output_rows if const_expr(output_rows != 0) else self.bm
        q_result = (
            from_tensor(
                self.q_acc, layout=make_layout((rows, KV_LORA)), data_format="nz"
            )
            if const_expr(rows != self.q_acc.shape[0])
            else self.q_acc
        )
        head_out = tile_slice(q2d, (rows, KV_LORA + self.rope), (tile, head))
        if const_expr(self.rope):
            if const_expr(self.replay):
                saved = tile_slice(qb_checkpoint, (rows, self.width), (tile, head))
                source_tail = saved[:valid, self.nope :]
            else:
                qb = qb_result if const_expr(qb_result is not None) else self.qb_acc
                source_tail = _nz_head_tile(
                    qb, rows, self.rope, tile, self.nope // self.rope, valid
                )
            if const_expr(self.local_fp or self.vector_tail):
                mem_copy(self.output.raw.next_write()[:valid, None], source_tail)
            else:
                mem_copy(head_out[:valid, KV_LORA : KV_LORA + self.rope], source_tail)
        if const_expr(self.wkb_prefetch):
            self.load_wkb_weight(wkb2d, head, 0)
        for k in range_constexpr(self.nope // BKW):
            weight = full_weight
            if const_expr(not self.wide_m):
                if const_expr(self.wkb_prefetch):
                    # Enqueue the next K64 panel before consuming the current
                    # slot. The final iteration must not advance the ring.
                    if const_expr(k + 1 < self.nope // BKW):
                        self.load_wkb_weight(wkb2d, head, k + 1)
                    if const_expr(wqb is not None and k == 0):
                        # Keep both current-head WKB requests ahead of the next
                        # head's WQB request on MTE2. Reuse the existing QB ring.
                        if tile == 0 and next_head < heads:
                            self.load_qb_weight(wqb, next_head, 0)
                else:
                    self.load_wkb_weight(wkb2d, head, k)
                weight = self.wkb_weight.next_read()
            a_layout = make_layout((rows, BKW))
            b_layout = make_layout((self.wkb_columns, BKW))
            mem_copy(
                from_tensor(self.a_l0.next_write(), layout=a_layout, data_format="nz"),
                _nz_head_tile(self.nope_l1, rows, BKW, tile, k, rows),
            )
            a = from_tensor(self.a_l0.next_read(), layout=a_layout, data_format="nz")
            for n in range_constexpr(KV_LORA // self.wkb_columns):
                mem_copy(
                    from_tensor(
                        self.b_l0.next_write(), layout=b_layout, data_format="nz"
                    ),
                    _nz_head_tile(
                        weight,
                        BKW,
                        self.wkb_columns,
                        k if const_expr(self.wide_m) else 0,
                        n,
                        BKW,
                    ).permute(1, 0),
                )
                matmul(
                    tile_slice(q_result, (rows, self.wkb_columns), (0, n)),
                    a,
                    from_tensor(
                        self.b_l0.next_read(), layout=b_layout, data_format="nz"
                    ),
                    init=k == 0,
                )
        if const_expr(self.quantize):
            scale_out = tile_slice(scales, (rows, 1), (tile, head))
            self.output.finish(
                q_result, head_out, scale_out, valid, tile * rows, rope_mode
            )
        elif const_expr(self.hif8 or self.vector_tail):
            self.output.finish(q_result, head_out, None, valid, tile * rows, rope_mode)
        else:
            mem_copy(
                head_out[:valid, :KV_LORA],
                _nz_head_tile(q_result, rows, KV_LORA, 0, 0, valid),
            )


class QbFourHeads:
    def __init__(self, bm, head_dim, q_lora):
        self.bm = bm
        self.head_dim = head_dim
        self.group_heads = 2 if bm == 16 else QB_GROUP_HEADS
        self.panel_k = 256 if bm == 16 else CUBE_BK
        self.width = self.group_heads * head_dim
        self.q_lora = q_lora
        self.b_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((self.panel_k, self.width)),
            depth=2,
            data_format="nz",
        )
        self.a_full = Buffer(MemLoc.L0A, dtypes.bfloat16, make_layout((bm, q_lora)))
        self.b_l0 = RingBuffer(
            MemLoc.L0B, dtypes.bfloat16, make_layout((head_dim, CUBE_BK)), depth=1
        )
        self.c_all = Buffer(MemLoc.L0C, dtypes.float32, make_layout((bm, self.width)))

    @jit
    def project_tile(self, weight, out_gm, group, m_tile, valid_heads):
        columns = valid_heads * self.head_dim
        for k_idx in range_constexpr(self.q_lora // self.panel_k):
            mem_copy(
                tile_slice(self.b_l1.next_write(), (self.panel_k, columns), (0, 0)),
                tile_slice(weight, (self.panel_k, columns), (k_idx, group)),
                options=copy_options(l2_cache_ctl=L2_LOAD_NOTALLOC_KEEP),
            )
            b_panel = self.b_l1.next_read().permute(1, 0)
            for inner in range_constexpr(self.panel_k // CUBE_BK):
                a_view = from_tensor(
                    self.a_full,
                    layout=make_layout((self.bm, CUBE_BK)),
                    offset=(k_idx * self.panel_k + inner * CUBE_BK) * 16 * ITEM_A16,
                    data_format="nz",
                )
                for head_part in range_constexpr(valid_heads):
                    mem_copy(
                        self.b_l0.next_write(),
                        tile_slice(
                            b_panel, (self.head_dim, CUBE_BK), (head_part, inner)
                        ),
                    )
                    c_view = from_tensor(
                        self.c_all,
                        layout=make_layout((self.bm, self.head_dim)),
                        offset=head_part * self.head_dim * 16 * ITEM_F32,
                        data_format="nz",
                    )
                    matmul(
                        c_view,
                        a_view,
                        self.b_l0.next_read(),
                        init=k_idx == 0 and inner == 0,
                    )
        mem_copy(
            tile_slice(out_gm, (self.bm, columns), (m_tile, group)),
            tile_slice(self.c_all, (self.bm, columns), (0, 0)),
        )

    @jit
    def project_owner(self, a_gm, weight, out_gm, n_total, m_tiles, block, blocks):
        full_groups = n_total // self.width
        tail_columns = n_total % self.width
        groups = (n_total + self.width - 1) // self.width
        if block < groups:
            for m_tile in cannbotdsl.range(0, m_tiles):
                staging_write = from_tensor(
                    self.b_l1.next_write(),
                    layout=make_layout((self.bm, self.q_lora)),
                    data_format="nz",
                )
                qa_tile = tile_slice(a_gm, (self.bm, self.q_lora), (m_tile, 0))
                mem_copy(
                    staging_write[: qa_tile.shape[0], None],
                    qa_tile,
                    options=copy_options(l2_cache_ctl=L2_LOAD_LAST_VICTIM),
                )
                staging_read = from_tensor(
                    self.b_l1.next_read(),
                    layout=make_layout((self.bm, self.q_lora)),
                    data_format="nz",
                )
                mem_copy(self.a_full, staging_read)
                for group in cannbotdsl.range(block, groups, blocks):
                    if group < full_groups:
                        self.project_tile(
                            weight,
                            out_gm,
                            group,
                            m_tile,
                            self.group_heads,
                        )
                    else:
                        for tail_heads in range_constexpr(1, self.group_heads):
                            if tail_columns == tail_heads * self.head_dim:
                                self.project_tile(
                                    tile_slice(
                                        weight,
                                        (self.q_lora, self.width),
                                        (0, full_groups),
                                    ),
                                    tile_slice(
                                        out_gm,
                                        make_tiler(
                                            (out_gm.shape[0], self.width),
                                            alignment=(1, 1),
                                        ),
                                        (0, full_groups),
                                    ),
                                    0,
                                    m_tile,
                                    tail_heads,
                                )


class NzProjection(_WindowProjection):
    def __init__(
        self,
        bm,
        width,
        l2_hint,
        weight_nz=True,
        resident_capable=False,
        panel_k=CUBE_BK,
        weight_l2_hint=0,
        use_actual_rows=False,
        reuse_a=False,
    ):
        self.weight_nz = weight_nz
        self.bm = bm
        self.width = width
        self.weight_panel_width = 2 * width if reuse_a else width
        self.l2_hint = l2_hint
        self.weight_l2_hint = weight_l2_hint
        self.use_actual_rows = use_actual_rows
        self.physical_rows = (
            (bm + CUBE_M_ALIGNMENT - 1) // CUBE_M_ALIGNMENT * CUBE_M_ALIGNMENT
        )
        self.panel_k = CUBE_BK if resident_capable else panel_k
        self.a_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((bm, self.panel_k)),
            depth=2,
            data_format="nz",
        )
        self.b_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout(
                (self.panel_k, self.weight_panel_width)
                if weight_nz
                else (self.weight_panel_width, self.panel_k)
            ),
            depth=2,
            data_format="nz",
        )
        self.a_l0 = RingBuffer(
            MemLoc.L0A, dtypes.bfloat16, make_layout((bm, CUBE_BK)), depth=2
        )
        self.b_l0 = RingBuffer(
            MemLoc.L0B,
            dtypes.bfloat16,
            make_layout((width, CUBE_BK)),
            depth=1 if width > 128 else 2,
        )
        self.c_l0 = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((bm, width)), depth=2
        )

        self.resident_capable = resident_capable
        if resident_capable and not reuse_a:
            self.a_full = Buffer(MemLoc.L1, dtypes.bfloat16, make_layout((bm, 1024)))

    @jit
    def load_panel(self, a_gm, weight, m_idx, n_idx, k_idx, valid_rows=None):
        activation = self.a_l1.next_write()
        source = tile_slice(a_gm, (self.bm, self.panel_k), (m_idx, k_idx))
        if const_expr(valid_rows is not None):
            mem_copy(
                activation[:valid_rows, None],
                source[:valid_rows, None],
                options=copy_options(l2_cache_ctl=self.l2_hint),
            )
        else:
            mem_copy(
                activation, source, options=copy_options(l2_cache_ctl=self.l2_hint)
            )
        _load_projection_weight(
            self.b_l1.next_write(),
            weight,
            self.weight_panel_width,
            self.panel_k,
            n_idx,
            k_idx,
            self.weight_nz,
            options=copy_options(l2_cache_ctl=self.weight_l2_hint),
        )

    @jit
    def multiply_panel(self, accumulator, first_panel):
        a_panel = self.a_l1.next_read()
        b_panel = _weight_operand(self.b_l1.next_read(), self.weight_nz)
        for inner in range_constexpr(self.panel_k // CUBE_BK):
            mem_copy(
                self.a_l0.next_write(),
                tile_slice(a_panel, (self.bm, CUBE_BK), (0, inner)),
            )
            mem_copy(
                self.b_l0.next_write(),
                tile_slice(b_panel, (self.width, CUBE_BK), (0, inner)),
            )
            matmul(
                accumulator,
                self.a_l0.next_read(),
                self.b_l0.next_read(),
                init=first_panel and inner == 0,
            )

    @jit
    def multiply_pair_panel(self, left, right, first_panel):
        a_panel = self.a_l1.next_read()
        b_panel = _weight_operand(self.b_l1.next_read(), self.weight_nz)
        for inner in range_constexpr(self.panel_k // CUBE_BK):
            mem_copy(
                self.a_l0.next_write(),
                tile_slice(a_panel, (self.bm, CUBE_BK), (0, inner)),
            )
            activation = self.a_l0.next_read()
            init = first_panel and inner == 0
            mem_copy(
                self.b_l0.next_write(),
                tile_slice(b_panel, (self.width, CUBE_BK), (0, inner)),
            )
            matmul(left, activation, self.b_l0.next_read(), init=init)
            mem_copy(
                self.b_l0.next_write(),
                tile_slice(b_panel, (self.width, CUBE_BK), (1, inner)),
            )
            matmul(right, activation, self.b_l0.next_read(), init=init)

    @jit
    def project_panels(self, a_gm, weight, m_idx, n_idx, first, last):
        accumulator = self.c_l0.next_write()
        # Queue GM -> L1 for the next panel while MTE1/MMAD consume the
        # previous slot. The last panel also handles a one-panel K group.
        self.load_panel(a_gm, weight, m_idx, n_idx, first)
        for k_idx in cannbotdsl.range(first, last - 1):
            self.load_panel(a_gm, weight, m_idx, n_idx, k_idx + 1)
            self.multiply_panel(accumulator, k_idx == first)
        self.multiply_panel(accumulator, last - first == 1)

    @jit
    def project_tile(self, a_gm, weight, out_gm, k_total, n_idx, m_tiles, m_begin=0):
        for m_tile in cannbotdsl.range(m_begin, m_tiles):
            self.project_panels(a_gm, weight, m_tile, n_idx, 0, k_total // self.panel_k)
            mem_copy(
                tile_slice(out_gm, (self.bm, self.width), (m_tile, n_idx)),
                self.c_l0.next_read(),
            )

    @jit
    def project_owner(
        self, a_gm, weight, out_gm, k_total, n_total, m_tiles, block, blocks, tokens
    ):
        n_tiles = n_total // self.width
        # A full M128 grid that fills one wave already uses every core.
        # Splitting those row tiles into M64 would reload WQB for each half.
        if a_gm.shape[0] < self.bm or (
            self.bm == 128
            and (
                tokens < self.bm
                or (
                    2 * n_tiles <= blocks
                    and (tokens != m_tiles * self.bm or m_tiles * n_tiles != blocks)
                )
            )
        ):
            self.project_window(
                a_gm,
                weight,
                out_gm,
                tokens,
                k_total,
                n_total,
                self.width,
                1,
                False,
                False,
                block,
                blocks,
            )
        else:
            self.project_grid(
                a_gm, weight, out_gm, k_total, n_total, m_tiles, block, blocks
            )

    @jit
    def row_tile_view(self, slot, width, physical_rows):
        return from_tensor(
            slot, layout=make_layout((physical_rows, width)), data_format="nz"
        )

    @jit
    def project_actual_rows(self, a_gm, weight, out_gm, k_total, n_idx, m_tile):
        valid_rows = tile_slice(a_gm, (self.bm, self.panel_k), (m_tile, 0)).shape[0]
        if self.physical_rows <= CUBE_M_ALIGNMENT:
            self.project_row_tile(
                a_gm,
                weight,
                out_gm,
                k_total,
                n_idx,
                m_tile,
                valid_rows,
                self.bm,
            )
        else:
            if valid_rows <= CUBE_M_ALIGNMENT:
                self.project_row_tile(
                    a_gm,
                    weight,
                    out_gm,
                    k_total,
                    n_idx,
                    m_tile,
                    valid_rows,
                    CUBE_M_ALIGNMENT,
                )
            else:
                if self.physical_rows <= 2 * CUBE_M_ALIGNMENT:
                    self.project_row_tile(
                        a_gm,
                        weight,
                        out_gm,
                        k_total,
                        n_idx,
                        m_tile,
                        valid_rows,
                        2 * CUBE_M_ALIGNMENT,
                    )
                else:
                    if valid_rows <= 2 * CUBE_M_ALIGNMENT:
                        self.project_row_tile(
                            a_gm,
                            weight,
                            out_gm,
                            k_total,
                            n_idx,
                            m_tile,
                            valid_rows,
                            2 * CUBE_M_ALIGNMENT,
                        )
                    else:
                        if valid_rows <= 3 * CUBE_M_ALIGNMENT:
                            self.project_row_tile(
                                a_gm,
                                weight,
                                out_gm,
                                k_total,
                                n_idx,
                                m_tile,
                                valid_rows,
                                3 * CUBE_M_ALIGNMENT,
                            )
                        else:
                            self.project_row_tile(
                                a_gm,
                                weight,
                                out_gm,
                                k_total,
                                n_idx,
                                m_tile,
                                valid_rows,
                                4 * CUBE_M_ALIGNMENT,
                            )

    @jit
    def project_row_tile(
        self,
        a_gm,
        weight,
        out_gm,
        k_total,
        n_idx,
        m_tile,
        valid_rows,
        physical_rows,
    ):
        bm = self.bm
        width = self.width
        c_view = self.row_tile_view(self.c_l0.next_write(), width, physical_rows)
        panels = k_total // self.panel_k
        _load_projection_weight(
            self.b_l1.next_write(),
            weight,
            width,
            self.panel_k,
            n_idx,
            0,
            self.weight_nz,
            options=copy_options(l2_cache_ctl=self.weight_l2_hint),
        )
        for k_idx in cannbotdsl.range(0, panels):
            mem_copy(
                self.row_tile_view(self.a_l1.next_write(), self.panel_k, physical_rows)[
                    :valid_rows, None
                ],
                tile_slice(a_gm, (bm, self.panel_k), (m_tile, k_idx)),
                options=copy_options(l2_cache_ctl=self.l2_hint),
            )
            if k_idx + 1 < panels:
                _load_projection_weight(
                    self.b_l1.next_write(),
                    weight,
                    width,
                    self.panel_k,
                    n_idx,
                    k_idx + 1,
                    self.weight_nz,
                    options=copy_options(l2_cache_ctl=self.weight_l2_hint),
                )
            a_panel = self.row_tile_view(
                self.a_l1.next_read(), self.panel_k, physical_rows
            )
            b_panel = _weight_operand(self.b_l1.next_read(), self.weight_nz)
            for inner in range_constexpr(self.panel_k // CUBE_BK):
                mem_copy(
                    self.row_tile_view(self.a_l0.next_write(), CUBE_BK, physical_rows),
                    tile_slice(a_panel, (physical_rows, CUBE_BK), (0, inner)),
                )
                mem_copy(
                    self.b_l0.next_write(),
                    tile_slice(b_panel, (width, CUBE_BK), (0, inner)),
                )
                matmul(
                    c_view,
                    self.row_tile_view(self.a_l0.next_read(), CUBE_BK, physical_rows),
                    self.b_l0.next_read(),
                    init=k_idx == 0 and inner == 0,
                )
        mem_copy(
            out_gm[
                m_tile * bm : m_tile * bm + valid_rows,
                n_idx * width : (n_idx + 1) * width,
            ],
            self.row_tile_view(self.c_l0.next_read(), width, physical_rows)[
                :valid_rows, None
            ],
        )

    @jit
    def project_grid(
        self, a_gm, weight, out_gm, k_total, n_total, m_tiles, block, blocks
    ):
        n_tiles = n_total // self.width
        for task in cannbotdsl.range(block, m_tiles * n_tiles, blocks):
            m_idx = task // n_tiles
            n_idx = task % n_tiles
            if self.use_actual_rows:
                self.project_actual_rows(a_gm, weight, out_gm, k_total, n_idx, m_idx)
            else:
                self.project_tile(
                    a_gm, weight, out_gm, k_total, n_idx, m_idx + 1, m_idx
                )

    @jit
    def project_k_fractals(self, a_gm, weight, m_idx, n_idx, start, end, step):
        # Source KN permits 32-element K alignment. Narrow only the group
        # whose endpoints cannot be expressed in full double-buffered panels.
        a_layout = make_layout((self.bm, step))
        b_layout = make_layout((self.width, step))
        b_l1_layout = (
            make_layout((step, self.width)) if const_expr(self.weight_nz) else b_layout
        )
        accumulator = self.c_l0.next_write()
        for i in cannbotdsl.range(start // step, end // step):
            mem_copy(
                from_tensor(self.a_l1.next_write(), layout=a_layout, data_format="nz"),
                tile_slice(a_gm, (self.bm, step), (m_idx, i)),
                options=copy_options(l2_cache_ctl=self.l2_hint),
            )
            _load_projection_weight(
                from_tensor(
                    self.b_l1.next_write(), layout=b_l1_layout, data_format="nz"
                ),
                weight,
                self.width,
                step,
                n_idx,
                i,
                self.weight_nz,
                options=copy_options(l2_cache_ctl=self.weight_l2_hint),
            )
            mem_copy(
                from_tensor(self.a_l0.next_write(), layout=a_layout, data_format="nz"),
                from_tensor(self.a_l1.next_read(), layout=a_layout, data_format="nz"),
            )
            mem_copy(
                from_tensor(self.b_l0.next_write(), layout=b_layout, data_format="nz"),
                _weight_operand(
                    from_tensor(
                        self.b_l1.next_read(), layout=b_l1_layout, data_format="nz"
                    ),
                    self.weight_nz,
                ),
            )
            matmul(
                accumulator,
                from_tensor(self.a_l0.next_read(), layout=a_layout, data_format="nz"),
                from_tensor(self.b_l0.next_read(), layout=b_layout, data_format="nz"),
                init=i == start // step,
            )

    @jit
    def project_k_group(self, a_gm, weight, m_idx, n_idx, part, single_k, k_total):
        start = part * single_k
        end = min(start + single_k, k_total)
        if single_k % self.panel_k == 0:
            self.project_panels(
                a_gm, weight, m_idx, n_idx, start // self.panel_k, end // self.panel_k
            )
        elif single_k % CUBE_BK == 0:
            self.project_k_fractals(a_gm, weight, m_idx, n_idx, start, end, CUBE_BK)
        elif single_k % 64 == 0:
            self.project_k_fractals(a_gm, weight, m_idx, n_idx, start, end, 64)
        else:
            self.project_k_fractals(a_gm, weight, m_idx, n_idx, start, end, 32)

    @jit
    def project_single_group(
        self, a_gm, weight, out_gm, n_groups, block, parts, panels
    ):
        if block < parts * n_groups:
            part = block // n_groups
            n_idx = block - part * n_groups
            first = part * panels
            self.project_panels(a_gm, weight, 0, n_idx, first, first + panels)
            mem_copy(
                tile_slice(out_gm, (self.bm, self.width), (part, n_idx)),
                self.c_l0.next_read(),
            )

    @jit
    def project_column_pair(
        self,
        a_gm,
        weight,
        out_gm,
        k_total,
        n_total,
        m_tiles,
        block,
        parts=1,
        out_m_stride=0,
    ):
        # Pair output tiles within one (M, K-split) group. Each FP32 accumulator
        # keeps the original K128 order and output tile, including for a single K group.
        n_groups = n_total // self.weight_panel_width
        panels = k_total // self.panel_k // parts
        m_idx = block // (parts * n_groups)
        part = block // n_groups % parts
        group = block % n_groups
        first = part * panels
        last = first + panels
        left = self.c_l0.next_write()
        right = self.c_l0.next_write()
        valid_rows = a_gm.shape[0] if const_expr(out_m_stride != 0) else None
        self.load_panel(a_gm, weight, m_idx, group, first, valid_rows)
        for k_idx in cannbotdsl.range(first, last - 1):
            self.load_panel(a_gm, weight, m_idx, group, k_idx + 1, valid_rows)
            self.multiply_pair_panel(left, right, k_idx == first)
        self.multiply_pair_panel(left, right, panels == 1)
        out_row = part * m_tiles + m_idx
        if const_expr(out_m_stride != 0):
            # Only the live rows are written, at the original padded split-K stride.
            row = out_row * out_m_stride
            column = group * self.weight_panel_width
            mem_copy(
                out_gm[row : row + valid_rows, column : column + self.width],
                self.c_l0.next_read()[:valid_rows, None],
            )
            mem_copy(
                out_gm[
                    row : row + valid_rows,
                    column + self.width : column + self.weight_panel_width,
                ],
                self.c_l0.next_read()[:valid_rows, None],
            )
        else:
            mem_copy(
                tile_slice(out_gm, (self.bm, self.width), (out_row, 2 * group)),
                self.c_l0.next_read(),
            )
            mem_copy(
                tile_slice(out_gm, (self.bm, self.width), (out_row, 2 * group + 1)),
                self.c_l0.next_read(),
            )

    @jit
    def project_kva_pairs(self, x, weight, out, k_total, n_total, block, out_m_stride):
        tail_column = n_total - self.width
        paired_cores = KVA_PAIR_PARTS * (tail_column // self.weight_panel_width)
        if block < paired_cores:
            self.project_column_pair(
                x,
                weight,
                out,
                k_total,
                tail_column,
                1,
                block,
                KVA_PAIR_PARTS,
                out_m_stride=out_m_stride,
            )
        elif block < paired_cores + KVA_PAIR_PARTS // 2:
            # Pair two K groups on the last N64 tile to keep eight MMADs per core.
            first_part = 2 * (block - paired_cores)
            panels = k_total // (KVA_PAIR_PARTS * CUBE_BK)
            for offset in range_constexpr(2):
                part = first_part + offset
                first = part * panels
                self.window_tile(
                    x,
                    weight,
                    out,
                    0,
                    tail_column,
                    x.shape[0],
                    part * out_m_stride,
                    self.bm,
                    self.width,
                    CUBE_BK,
                    first,
                    first + panels,
                )

    @jit
    def project_front_groups(
        self,
        a_gm,
        weight,
        out_gm,
        k_total,
        n_total,
        m_tiles,
        block,
        blocks,
        parts,
        single_n,
        split,
        direct_panels=0,
        compact_tail=False,
    ):
        tokens = a_gm.shape[0]
        n_groups = n_total // self.width
        # The split count and K dimension are runtime values in the shared program.
        direct = False
        direct_parts = 0
        if direct_panels > 0:
            group_k = direct_panels * self.panel_k
            direct_parts = k_total // group_k
            direct = (
                k_total % group_k == 0
                and n_total % self.width == 0
                and direct_parts > 1
                and tokens == self.bm
                and m_tiles == 1
                and single_n == self.width
                and out_gm.shape[0] == self.bm * direct_parts
                and blocks >= direct_parts * n_groups
            )
        compact = (
            compact_tail
            and n_total % self.width == 0
            and 64 < tokens <= COMPACT_HEAD_ROWS
            and m_tiles == 1
            and single_n == self.width
            and parts * n_groups <= blocks
            and k_total % (parts * CUBE_BK) == 0
            if const_expr(split and self.bm == PREFILL_ROWS)
            else False
        )
        if compact:
            if block < parts * n_groups:
                part = block // n_groups
                column = (block % n_groups) * self.width
                # One compact tile reads each B panel once; partial sums keep the padded M stride.
                panels = k_total // (parts * CUBE_BK)
                first = part * panels
                # One compact tile reads each B panel once; partial sums keep the padded M stride.
                self.window_tile(
                    a_gm,
                    weight,
                    out_gm,
                    0,
                    column,
                    tokens,
                    part * self.bm,
                    COMPACT_HEAD_ROWS,
                    self.width,
                    CUBE_BK,
                    first,
                    first + panels,
                )
        elif direct:
            self.project_single_group(
                a_gm, weight, out_gm, n_groups, block, direct_parts, direct_panels
            )
        elif (tokens < self.bm and not self.use_actual_rows) or (
            self.bm == 128 and 2 * parts * n_groups <= blocks
        ):
            self.project_window(
                a_gm,
                weight,
                out_gm,
                tokens,
                k_total,
                n_total,
                self.width,
                parts,
                split,
                False,
                block,
                blocks,
            )
        elif (
            tokens == self.bm
            and m_tiles == 1
            and single_n == self.width
            and parts * n_groups <= blocks
            and (k_total // self.panel_k) % parts == 0
            if const_expr(split)
            else False
        ):
            # Split kernels use K128/K256 panels and the input K is 256-aligned.
            self.project_single_group(
                a_gm,
                weight,
                out_gm,
                n_groups,
                block,
                parts,
                (k_total // self.panel_k) // parts,
            )
        else:
            self.project_kn_groups(
                a_gm,
                weight,
                out_gm,
                k_total,
                n_total,
                m_tiles,
                block,
                blocks,
                parts,
                single_n,
                split,
            )

    @jit
    def project_kn_groups(
        self,
        a_gm,
        weight,
        out_gm,
        k_total,
        n_total,
        m_tiles,
        block,
        blocks,
        parts,
        single_n,
        split,
    ):
        n_groups = n_total // single_n
        tiles_per_group = single_n // self.width
        single_k = (k_total + parts - 1) // parts
        for task in cannbotdsl.range(block, m_tiles * parts * n_groups, blocks):
            m_idx = task // (parts * n_groups)
            part = task // n_groups % parts
            n_start = (task % n_groups) * tiles_per_group
            if (
                self.resident_capable
                and not self.use_actual_rows
                and not split
                and k_total == 1024
            ):
                self.project_resident_row(
                    a_gm, weight, out_gm, m_idx, n_start, n_start + tiles_per_group
                )
            else:
                for n_idx in cannbotdsl.range(n_start, n_start + tiles_per_group):
                    if split:
                        self.project_k_group(
                            a_gm, weight, m_idx, n_idx, part, single_k, k_total
                        )
                        mem_copy(
                            tile_slice(
                                out_gm,
                                (self.bm, self.width),
                                (m_idx + part * m_tiles, n_idx),
                            ),
                            self.c_l0.next_read(),
                        )
                    elif self.use_actual_rows and a_gm.shape[0] < self.bm:
                        self.project_actual_rows(
                            a_gm, weight, out_gm, k_total, n_idx, m_idx
                        )
                    else:
                        self.project_tile(
                            a_gm, weight, out_gm, k_total, n_idx, m_idx + 1, m_idx
                        )

    @jit
    def project_resident_row(self, a_gm, weight, out_gm, m_idx, n_start, n_tiles):
        mem_copy(
            self.a_full,
            tile_slice(a_gm, (self.bm, 1024), (m_idx, 0)),
            options=copy_options(l2_cache_ctl=self.l2_hint),
        )
        for n_idx in cannbotdsl.range(n_start, n_tiles):
            c_view = self.c_l0.next_write()
            for k_idx in cannbotdsl.range(0, 1024 // CUBE_BK):
                mem_copy(
                    self.a_l0.next_write(),
                    tile_slice(self.a_full, (self.bm, CUBE_BK), (0, k_idx)),
                )
                _load_projection_weight(
                    self.b_l1.next_write(),
                    weight,
                    self.width,
                    CUBE_BK,
                    n_idx,
                    k_idx,
                    self.weight_nz,
                )
                mem_copy(
                    self.b_l0.next_write(),
                    _weight_operand(self.b_l1.next_read(), self.weight_nz),
                )
                matmul(
                    c_view,
                    self.a_l0.next_read(),
                    self.b_l0.next_read(),
                    init=k_idx == 0,
                )
            mem_copy(
                tile_slice(out_gm, (self.bm, self.width), (m_idx, n_idx)),
                self.c_l0.next_read(),
            )


class WkbProjection:
    def __init__(self, bm, group_columns=False, column_width=0, weight_l2_hint=0):
        self.bm = bm
        self.group_columns = group_columns
        self.fixed_columns = column_width
        self.weight_l2_hint = weight_l2_hint
        self.columns = column_width or (4 * CUBE_BK if group_columns else CUBE_BK)
        operand_dtype = dtypes.bfloat16
        self.a_l1 = RingBuffer(
            MemLoc.L1, operand_dtype, make_layout((bm, BKW)), depth=2, data_format="nz"
        )
        self.b_l1 = RingBuffer(
            MemLoc.L1,
            operand_dtype,
            make_layout((BKW, self.columns)),
            depth=2,
            data_format="nz",
        )
        self.a_l0 = RingBuffer(
            MemLoc.L0A, operand_dtype, make_layout((bm, BKW)), depth=1
        )
        self.b_l0 = RingBuffer(
            MemLoc.L0B,
            operand_dtype,
            make_layout((column_width or CUBE_BK, BKW)),
            depth=1,
        )
        self.c_l0 = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((bm, self.columns)), depth=2
        )

    @jit
    def project_full_head(self, q_proj, wkb2d, q2d, head, dn, head_dim, kvr, m_tile):
        row = m_tile * self.bm
        c_view = self.c_l0.next_write()
        for k_idx in cannbotdsl.range(0, dn // BKW):
            mem_copy(
                self.a_l1.next_write(),
                q_proj[
                    row : row + self.bm,
                    head * head_dim + k_idx * BKW : head * head_dim + (k_idx + 1) * BKW,
                ],
                options=copy_options(l2_cache_ctl=L2_LOAD_LAST_VICTIM),
            )
            mem_copy(
                self.b_l1.next_write(),
                tile_slice(
                    wkb2d, (BKW, self.columns), ((head * dn + k_idx * BKW) // BKW, 0)
                ),
                options=copy_options(l2_cache_ctl=self.weight_l2_hint),
            )
            mem_copy(self.a_l0.next_write(), self.a_l1.next_read())
            a_view = self.a_l0.next_read()
            b_panel = self.b_l1.next_read()
            for n_chunk in range_constexpr(4):
                mem_copy(
                    self.b_l0.next_write(),
                    tile_slice(b_panel, (BKW, CUBE_BK), (0, n_chunk)).permute(1, 0),
                )
                matmul(
                    tile_slice(c_view, (self.bm, CUBE_BK), (0, n_chunk)),
                    a_view,
                    self.b_l0.next_read(),
                    init=k_idx == 0,
                )
        valid = min(self.bm, q2d.shape[0] - row)
        mem_copy(
            q2d[row : row + valid, head * kvr : head * kvr + self.columns],
            self.c_l0.next_read()[:valid, None],
        )

    @jit
    def project_m_tile(
        self,
        q_proj,
        wkb2d,
        q2d,
        head,
        dn,
        head_dim,
        kvr,
        row,
        n_chunk,
        tile_rows,
        columns,
    ):
        col_base = head * head_dim
        out_base = head * kvr
        c_view = from_tensor(
            self.c_l0.next_write(),
            layout=make_layout((tile_rows, columns)),
            data_format="nz",
        )
        for k_idx in cannbotdsl.range(0, dn // BKW):
            mem_copy(
                from_tensor(
                    self.a_l1.next_write(),
                    layout=make_layout((tile_rows, BKW)),
                    data_format="nz",
                ),
                q_proj[
                    row : row + tile_rows,
                    col_base + k_idx * BKW : col_base + (k_idx + 1) * BKW,
                ],
                options=copy_options(l2_cache_ctl=L2_LOAD_LAST_VICTIM),
            )
            mem_copy(
                from_tensor(
                    self.a_l0.next_write(),
                    layout=make_layout((tile_rows, BKW)),
                    data_format="nz",
                ),
                from_tensor(
                    self.a_l1.next_read(),
                    layout=make_layout((tile_rows, BKW)),
                    data_format="nz",
                ),
            )
            b_layout = make_layout((BKW, columns))
            b_transposed = make_layout((columns, BKW))
            mem_copy(
                from_tensor(self.b_l1.next_write(), layout=b_layout, data_format="nz"),
                tile_slice(
                    wkb2d, (BKW, columns), (head * (dn // BKW) + k_idx, n_chunk)
                ),
                options=copy_options(l2_cache_ctl=self.weight_l2_hint),
            )
            weight = from_tensor(
                self.b_l1.next_read(), layout=b_layout, data_format="nz"
            )
            mem_copy(
                from_tensor(
                    self.b_l0.next_write(), layout=b_transposed, data_format="nz"
                ),
                weight.permute(1, 0),
            )
            matmul(
                c_view,
                from_tensor(
                    self.a_l0.next_read(),
                    layout=make_layout((tile_rows, BKW)),
                    data_format="nz",
                ),
                from_tensor(
                    self.b_l0.next_read(), layout=b_transposed, data_format="nz"
                ),
                init=k_idx == 0,
            )
        valid = min(tile_rows, q2d.shape[0] - row)
        result = from_tensor(
            self.c_l0.next_read(),
            layout=make_layout((tile_rows, columns)),
            data_format="nz",
        )
        mem_copy(
            q2d[
                row : row + valid,
                out_base + n_chunk * columns : out_base + (n_chunk + 1) * columns,
            ],
            result[:valid, None],
        )

    @jit
    def project_columns(
        self,
        q_proj,
        wkb2d,
        q2d,
        heads,
        dn,
        head_dim,
        kvr,
        m_tiles,
        block,
        blocks,
        tokens,
        columns,
    ):
        chunks = KV_LORA // columns
        row_tiles = m_tiles
        if self.bm == 128 and tokens <= self.bm - M_TAIL_ROWS:
            wide = (tokens + M_TAIL_ROWS - 1) // 64
            row_tiles = (
                wide + (max(0, tokens - wide * 64) + M_TAIL_ROWS - 1) // M_TAIL_ROWS
            )
        for task in cannbotdsl.range(block, row_tiles * heads * chunks, blocks):
            m_tile = task // (heads * chunks)
            head = task // chunks % heads
            n_chunk = task % chunks
            if self.bm == 128 and tokens <= self.bm - M_TAIL_ROWS:
                wide = (tokens + M_TAIL_ROWS - 1) // 64
                if m_tile < wide:
                    self.project_m_tile(
                        q_proj,
                        wkb2d,
                        q2d,
                        head,
                        dn,
                        head_dim,
                        kvr,
                        m_tile * 64,
                        n_chunk,
                        64,
                        columns,
                    )
                else:
                    row = wide * 64 + (m_tile - wide) * M_TAIL_ROWS
                    self.project_m_tile(
                        q_proj,
                        wkb2d,
                        q2d,
                        head,
                        dn,
                        head_dim,
                        kvr,
                        row,
                        n_chunk,
                        M_TAIL_ROWS,
                        columns,
                    )
            elif self.bm > M_TAIL_ROWS and m_tile * self.bm + M_TAIL_ROWS >= tokens:
                self.project_m_tile(
                    q_proj,
                    wkb2d,
                    q2d,
                    head,
                    dn,
                    head_dim,
                    kvr,
                    m_tile * self.bm,
                    n_chunk,
                    M_TAIL_ROWS,
                    columns,
                )
            else:
                self.project_m_tile(
                    q_proj,
                    wkb2d,
                    q2d,
                    head,
                    dn,
                    head_dim,
                    kvr,
                    m_tile * self.bm,
                    n_chunk,
                    self.bm,
                    columns,
                )

    @jit
    def project_grid(
        self,
        q_proj,
        wkb2d,
        q2d,
        heads,
        dn,
        head_dim,
        kvr,
        m_tiles,
        block,
        blocks,
        tokens,
    ):
        if const_expr(self.fixed_columns != 0):
            # Keep the original M128/M64/M16 row partition, including tails.
            # The host guard balances both N stripes across the same core quota.
            self.project_columns(
                q_proj,
                wkb2d,
                q2d,
                heads,
                dn,
                head_dim,
                kvr,
                m_tiles,
                block,
                blocks,
                tokens,
                self.fixed_columns,
            )
        elif self.group_columns and m_tiles * heads >= blocks:
            for task in cannbotdsl.range(block, m_tiles * heads, blocks):
                self.project_full_head(
                    q_proj,
                    wkb2d,
                    q2d,
                    task % heads,
                    dn,
                    head_dim,
                    kvr,
                    task // heads,
                )
        else:
            # Split an output head only as far as the current quota needs.
            # A 16-column BF16 slice is one aligned 32-byte output block.
            head_tasks = m_tiles * heads
            for shift in range_constexpr(4):
                chunks = 4 << shift
                if (shift == 0 or head_tasks * (chunks // 2) < blocks) and (
                    shift == 3 or head_tasks * chunks >= blocks
                ):
                    self.project_columns(
                        q_proj,
                        wkb2d,
                        q2d,
                        heads,
                        dn,
                        head_dim,
                        kvr,
                        m_tiles,
                        block,
                        blocks,
                        tokens,
                        KV_LORA // chunks,
                    )


@jit
def project_wkb(
    bm,
    allow_grouped,
    q_proj,
    wkb2d,
    q2d,
    heads,
    dn,
    head_dim,
    kvr,
    m_tiles,
    block,
    blocks,
    tokens,
    column_width=0,
    weight_l2_hint=0,
):
    # The whole-head and narrow tiles reuse the same physical buffers.
    grouped = allow_grouped and bm <= 64
    projection = WkbProjection(
        bm,
        group_columns=grouped,
        column_width=column_width,
        weight_l2_hint=weight_l2_hint,
    )
    projection.project_grid(
        q_proj, wkb2d, q2d, heads, dn, head_dim, kvr, m_tiles, block, blocks, tokens
    )


VECTOR_SEG = 64  # FP32 lanes in a 256-byte vector register.
HALF = VECTOR_SEG // 2
PAD_SEG = 2 * VECTOR_SEG
ROPE_HEAD_BATCH = 4
ROPE_BATCH_MIN_TILE_ROWS = 128
Q_LORA_MAX = 2048
KVR_MAX = KV_LORA + ROPE_DIM_MAX
GROUPS = 4  # Four independent descales cover the 512-element latent row.
GROUP_SIZE = 128
GROUP_AMAX_FLOOR = (
    0.0001  # Lower bound on a group maximum before computing its descale.
)
FP8_MAX = 448.0  # Largest finite E4M3FN value.
FP8_NORMAL_PEAK = FP8_MAX * (2.0**-126)
FP32_NORMAL_RECIP = 2.0**126
PA_NZ_FP8_PLANE_ELEMS = 32  # FP8 and HiF8 use one byte per element.
HIF8_MAX = 32768.0  # Largest finite HiF8 value.
HIF8_NORMAL_PEAK = 2.0**-111  # 2**-126 * HIF8_MAX
AMAX_VECTOR_LANES = 64
# Beyond 1024 tokens, replay QB when retaining FP32 Q would also exceed L2.
HIF8_QB_CHECKPOINT_MIN_TOKENS = 1025


@jit
def write_quantized_cache_row(cache, cache_index, payload_read, token, kvr, cache_mode):
    row_tiler = make_tiler((1, kvr), alignment=(1, 16))
    if const_expr(isinstance(kvr, int)):
        byte_view = tile_slice(payload_read, (1, kvr), (0, 0))
    else:
        # The RingBuffer slot already carries E4M3FN or the uint8 HiF8 encoding.
        byte_view = from_tensor(payload_read, layout=make_layout((1, kvr)))
    if cache_mode == 0:
        slot = cache_index[token]
        if slot >= 0 and slot < cache.shape[0] * cache.shape[1]:
            cache_2d = cache_row_view(cache, slot // cache.shape[1])
            mem_copy(
                tile_slice(cache_2d, row_tiler, (slot % cache.shape[1], 0)), byte_view
            )
    else:
        write_row_panz(cache, cache_index, payload_read, token, PA_NZ_FP8_PLANE_ELEMS)


class Bf16RowReader:
    def __init__(self, capacity):
        self.input = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((1, capacity)), depth=2
        )
        self.output = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((1, capacity)), depth=2
        )

    @jit
    def read(self, source, columns, token):
        tiler = make_tiler((1, columns), alignment=(1, VECTOR_SEG))
        mem_copy(self.input.next_write(), tile_slice(source, tiler, (token, 0)))
        src = self.input.next_read()
        dst = self.output.next_write()
        with vf(mode="simd"):
            for offset in cannbotdsl.range(0, columns, VECTOR_SEG):
                value = vload_unpack(src, offset, unpack_mode=UnpackMode.B16_TO_B32)
                value = vcast(value, dtypes.float32, mask=full_mask())
                vstore(dst, offset, value, full_mask())
            vmem_bar(mode="vst_vld")
        return self.output.next_read()


@jit
def _rms_square_sum(total, value, one):
    return vadd(
        total,
        vreduce_sum(vmul(value, value, mask=full_mask()), mask=full_mask()),
        mask=one,
    )


# BF16 values can be almost 2**128. The scaled sum stays finite even
# for a full row of maximum BF16 values. Keep the original reduction
# for ordinary and small rows (scaling those alone would underflow).
RMS_DOWN = 2.0**-72
RMS_UP = 2.0**72


@jit
def _rms_root(total, scaled, inverse, epsilon, one):
    mean = vadds(vmuls(total, inverse, mask=one), epsilon, mask=one)
    large = vlt(vdups(FP32_NORMAL_RECIP, dtypes.float32, mask=one), mean, mask=one)
    eps = vadds(vdups(0.0, dtypes.float32, mask=one), epsilon, mask=one)
    eps = vmuls(vmuls(eps, RMS_DOWN, mask=one), RMS_DOWN, mask=one)
    rescue = vadd(vmuls(scaled, inverse, mask=one), eps, mask=one)
    root = vsqrt(vselect(rescue, mean, cond_mask=large), mask=one)
    return vselect(vmuls(root, RMS_UP, mask=one), root, cond_mask=large)


@jit
def _sum_residual(left, right, total):
    mask = full_mask()
    delta = vsub(total, left, mask=mask)
    low = vsub(left, vsub(total, delta, mask=mask), mask=mask)
    return vadd(low, vsub(right, delta, mask=mask), mask=mask)


class SplitKRowReader:
    def __init__(self, capacity, parts, wide=False):
        self.parts = parts
        self.wide = wide
        # Use the same 128 KiB for one wide QA stripe or two ordinary rows.
        depth = 1 if wide else 2
        self.input = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((1, FRONT_INPUT_BYTES // (depth * ITEM_F32))),
            depth=depth,
        )
        self.output = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((1, capacity)), depth=2
        )

    @jit
    def reduce_segment(self, src, columns, offset):
        if const_expr(self.wide):
            # TwoSum keeps the low bits that become significant when the
            # large K panels nearly cancel. Round only the corrected QA.
            mask = full_mask()
            total = vload(src, offset)
            error = vdups(0.0, dtypes.float32, mask=mask)
            for part in cannbotdsl.range(1, self.parts):
                term = vload(src, part * columns + offset)
                updated = vadd(total, term, mask=mask)
                error = vadd(error, _sum_residual(total, term, updated), mask=mask)
                total = updated
            # Inf - Inf in the correction must preserve the original sum.
            value = vselect(
                vadd(total, error, mask=mask),
                total,
                cond_mask=veq(error, error, mask=mask),
            )
        else:
            value = vadd(
                vload(src, offset), vload(src, columns + offset), mask=full_mask()
            )
            for pair in cannbotdsl.range(1, self.parts // 2):
                second = vadd(
                    vload(src, 2 * pair * columns + offset),
                    vload(src, (2 * pair + 1) * columns + offset),
                    mask=full_mask(),
                )
                value = vadd(value, second, mask=full_mask())
            if self.parts % 2 != 0:
                value = vadd(
                    value,
                    vload(src, (self.parts - 1) * columns + offset),
                    mask=full_mask(),
                )
        value = vcast(
            value, dtypes.bfloat16, mask=full_mask(), rounding=RoundingMode.RN
        )
        return vcast(value, dtypes.float32, mask=full_mask())

    @jit
    def _load_parts(self, source, columns, token, start):
        rows = source.shape[0] // self.parts
        # One strided GM -> UB transfer gathers this token from every K group.
        packed = make_layout((self.parts, columns))
        mem_copy(
            from_tensor(self.input.next_write(), layout=packed),
            from_tensor(
                source,
                layout=make_layout(
                    (self.parts, columns),
                    stride=(rows * source.stride[0], source.stride[1]),
                ),
                offset=(token * source.stride[0] + start) * ITEM_F32,
            ),
        )
        return self.input.next_read()

    @jit
    def read_wide(self, source, columns, token):
        # At most 64 K groups. Keep one N stripe per UB slot and assemble
        # the BF16-rounded row before the ordinary, ordered RMS reduction.
        stripe = KV_LORA
        dst = self.output.next_write()
        for start in cannbotdsl.range(0, columns, stripe):
            src = self._load_parts(source, stripe, token, start)
            with vf(mode="simd"):
                for offset in cannbotdsl.range(0, stripe, VECTOR_SEG):
                    value = self.reduce_segment(src, stripe, offset)
                    vstore(dst, start + offset, value, full_mask())
                vmem_bar(mode="vst_vld")
        return self.output.next_read()

    @jit
    def read(
        self, source, columns, token, rms_scalar=None, inv_columns=0.0, norm_eps=0.0
    ):
        src = self._load_parts(source, columns, token, 0)
        dst = self.output.next_write()
        if const_expr(rms_scalar is not None):
            with vf(mode="simd"):
                # The dynamic loop carries an accumulator initialized in this VF.
                one = update_mask(1, elem_bits=32)[0]
                total = vdups(0.0, dtypes.float32, mask=one)
                scaled = vdups(0.0, dtypes.float32, mask=one)
                for offset in cannbotdsl.range(0, columns, VECTOR_SEG):
                    value = self.reduce_segment(src, columns, offset)
                    vstore(dst, offset, value, full_mask())
                    # RMS uses the same BF16-rounded value as the output pass.
                    total = _rms_square_sum(total, value, one)
                    scaled = _rms_square_sum(
                        scaled, vmuls(value, RMS_DOWN, mask=full_mask()), one
                    )
                root = _rms_root(total, scaled, inv_columns, norm_eps, one)
                vstore_first(rms_scalar, 0, root)
                vmem_bar(mode="vst_vld")
        else:
            with vf(mode="simd"):
                for offset in cannbotdsl.range(0, columns, VECTOR_SEG):
                    value = self.reduce_segment(src, columns, offset)
                    vstore(dst, offset, value, full_mask())
                vmem_bar(mode="vst_vld")
        return self.output.next_read()


# A single BF16 extreme times a unit-bounded operand needs up to 13 extra
# exponent bits for K <= 8192. Scale epsilon by the square for RMSNorm.
_REPLAY_DOWN = 2.0**-16
_REPLAY_DOWN_SQ = _REPLAY_DOWN * _REPLAY_DOWN


@jit
def _replay_projection(x, source, token, columns, parts, row, nz, max_parts):
    # One K16 panel for 64 outputs, either four NZ planes or 64 ND rows.
    pack = 16 if const_expr(nz) else 1
    tile = (VECTOR_SEG // pack, 16 * pack)
    if const_expr(nz):
        planes = make_tensor(
            make_pointer(dtypes.bfloat16, source, MemLoc.GM),
            make_layout((columns // pack, x.shape[1] * pack)),
        )
    else:
        planes = source
    inputs = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, 16)))
    weights = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout(tile))
    partials = Buffer(MemLoc.UB, dtypes.float32, make_layout((max_parts, VECTOR_SEG)))
    panels = x.shape[1] // (parts * 16)
    for column in cannbotdsl.range(0, columns // VECTOR_SEG):
        for part in cannbotdsl.range(0, parts):
            with vf(mode="simd"):
                mask = full_mask()
                vstore(
                    partials,
                    part * VECTOR_SEG,
                    vdups(0.0, dtypes.float32, mask=mask),
                    mask,
                )
                vmem_bar(mode="vst_vld")
            for panel in cannbotdsl.range(part * panels, (part + 1) * panels):
                mem_copy(inputs, tile_slice(x, (1, 16), (token, panel)))
                mem_copy(weights, tile_slice(planes, tile, (column, panel)))
                with vf(mode="simd"):
                    mask = full_mask()
                    lane = varange(0, dtypes.uint32)
                    plane = vshr(lane, 4, mask=mask) if const_expr(nz) else lane
                    index = vadd(lane, vmuls(plane, 15 * pack, mask=mask), mask=mask)
                    # Keep small terms when large products cancel within a K16
                    # update. Fold the error into FP32 before the next panel.
                    acc = vload(partials, part * VECTOR_SEG)
                    error = vdups(0.0, dtypes.float32, mask=mask)
                    for k in cannbotdsl.range(0, 16):
                        a = vcast(vload_broadcast(inputs, k), dtypes.float32, mask=mask)
                        b = vcast(
                            vgather(weights, index, mask=mask),
                            dtypes.float32,
                            mask=mask,
                        )
                        product = vmul(vmuls(a, _REPLAY_DOWN, mask=mask), b, mask=mask)
                        updated = vadd(acc, product, mask=mask)
                        error = vadd(
                            error, _sum_residual(acc, product, updated), mask=mask
                        )
                        acc = updated
                        index = vadds(index, pack, mask=mask)
                    vstore(
                        partials, part * VECTOR_SEG, vadd(acc, error, mask=mask), mask
                    )
                    vmem_bar(mode="vst_vld")
        with vf(mode="simd"):
            mask = full_mask()
            value = vdups(0.0, dtypes.float32, mask=mask)
            for pair in cannbotdsl.range(0, parts // 2):
                a = vload(partials, 2 * pair * VECTOR_SEG)
                b = vload(partials, (2 * pair + 1) * VECTOR_SEG)
                value = vadd(value, vadd(a, b, mask=mask), mask=mask)
            if parts % 2 != 0:
                value = vadd(
                    value, vload(partials, (parts - 1) * VECTOR_SEG), mask=mask
                )
            rounded = vcast(value, dtypes.bfloat16, mask=mask, rounding=RoundingMode.RN)
            vstore(
                row,
                column * VECTOR_SEG,
                vcast(rounded, dtypes.float32, mask=mask),
                mask,
            )
            vmem_bar(mode="vst_vld")


class QaRmsNorm:
    def __init__(self, split=False, parts=1, wide=False):
        self.wide = wide
        self.parts = parts
        self.row = (
            SplitKRowReader(Q_LORA_MAX, parts, wide)
            if split
            else Bf16RowReader(Q_LORA_MAX)
        )
        self.gamma = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((1, Q_LORA_MAX)), depth=1
        )
        self.out_bf16 = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((1, Q_LORA_MAX)), depth=2
        )
        self.scalar = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, 8)))

    @jit
    def zero_tail(self, out_gm, q_lora, start, stride):
        row_tiler = make_tiler((1, q_lora), alignment=(1, VECTOR_SEG))
        for row in cannbotdsl.range(start, out_gm.shape[0], stride):
            out_write = self.out_bf16.next_write()
            with vf(mode="simd"):
                zero_mask = update_mask(2 * VECTOR_SEG, elem_bits=16)[0]
                zero = vdups(0.0, dtypes.bfloat16, mask=zero_mask)
                for column in range_constexpr(Q_LORA_MAX // (2 * VECTOR_SEG)):
                    vstore(out_write, column * (2 * VECTOR_SEG), zero, zero_mask)
                vmem_bar(mode="vst_vld")
            mem_copy(
                tile_slice(out_gm, row_tiler, (row, 0)),
                from_tensor(self.out_bf16.next_read(), layout=make_layout((1, q_lora))),
            )

    @jit
    def _root(self, row_read, q_lora, inv_q_lora, norm_eps, slot=0):
        with vf(mode="simd"):
            one = update_mask(1, elem_bits=32)[0]
            total = vdups(0.0, dtypes.float32, mask=one)
            scaled = vdups(0.0, dtypes.float32, mask=one)
            for offset in cannbotdsl.range(0, q_lora, VECTOR_SEG):
                value = vload(row_read, offset)
                total = _rms_square_sum(total, value, one)
                scaled = _rms_square_sum(
                    scaled, vmuls(value, RMS_DOWN, mask=full_mask()), one
                )
            root = _rms_root(total, scaled, inv_q_lora, norm_eps, one)
            vstore_first(self.scalar, slot, root)
            vmem_bar(mode="vst_vld")

    @jit
    def _write_qr(self, row_read, gamma_read, out_write, q_lora, qr_scale):
        with vf(mode="simd"):
            divisor = vload_broadcast(self.scalar, 0)
            for segment in cannbotdsl.range(0, q_lora, VECTOR_SEG):
                value = vload(row_read, segment)
                normalized = vdiv(value, divisor, mask=full_mask(), precision_mode=True)
                normalized = vmul(
                    normalized, vload(gamma_read, segment), mask=full_mask()
                )
                normalized = vmuls(normalized, qr_scale, mask=full_mask())
                vstore_pack(
                    out_write,
                    segment,
                    vcast(
                        normalized,
                        dtypes.bfloat16,
                        mask=full_mask(),
                        rounding=RoundingMode.RN,
                    ),
                    full_mask(),
                    pack_mode=PackMode.B32_TO_B16,
                )
            vmem_bar(mode="vst_vld")

    @jit
    def process_rows_bf16(
        self,
        ws_raw,
        gamma_gm,
        out_gm,
        q_lora,
        norm_eps,
        qr_scale,
        start,
        stride,
        rows,
        fuse_split_rms=False,
        replay_x=None,
        qa_address=0,
    ):
        row_tiler = make_tiler((1, q_lora), alignment=(1, VECTOR_SEG))
        inv_q_lora = 1.0 / dtypes.float32(q_lora)
        mem_copy(self.gamma.next_write(), tile_slice(gamma_gm, row_tiler, (0, 0)))
        gamma_read = self.gamma.next_read()
        for token in cannbotdsl.range(start, rows, stride):
            if const_expr(fuse_split_rms):
                row_read = self.row.read(
                    ws_raw, q_lora, token, self.scalar, inv_q_lora, norm_eps
                )
            else:
                if const_expr(self.wide):
                    row_read = self.row.read_wide(ws_raw, q_lora, token)
                else:
                    row_read = self.row.read(ws_raw, q_lora, token)
                self._root(row_read, q_lora, inv_q_lora, norm_eps)
            if const_expr(replay_x is not None):
                # Reuse the divisor already computed for this token. No extra
                # reduction, host-side tensor read or launch on the normal path.
                bits = from_tensor(self.scalar, dtype=dtypes.int32)
                if is_aiv():
                    if qa_address != 0 and (bits[0, 0] & 0x7FFFFFFF) >= FP32_INF_BITS:
                        retry = Buffer(
                            MemLoc.UB, dtypes.float32, make_layout((1, Q_LORA_MAX))
                        )
                        _replay_projection(
                            replay_x,
                            qa_address,
                            token,
                            q_lora,
                            self.parts,
                            retry,
                            nz=True,
                            max_parts=_QA_MAX_PARTS,
                        )
                        # Preserve the original UB row and divisor on a failed retry.
                        self._root(
                            retry,
                            q_lora,
                            inv_q_lora,
                            norm_eps * _REPLAY_DOWN_SQ,
                            slot=1,
                        )
                        if bits[0, 1] > 0 and bits[0, 1] < FP32_INF_BITS:
                            with vf(mode="simd"):
                                for offset in cannbotdsl.range(0, q_lora, VECTOR_SEG):
                                    vstore(
                                        row_read,
                                        offset,
                                        vload(retry, offset),
                                        full_mask(),
                                    )
                                vstore_first(
                                    self.scalar, 0, vload_broadcast(self.scalar, 1)
                                )
                                vmem_bar(mode="vst_vld")
            # One producer and one publication of each QR row, including retries.
            out_write = self.out_bf16.next_write()
            self._write_qr(row_read, gamma_read, out_write, q_lora, qr_scale)
            mem_copy(
                tile_slice(out_gm, row_tiler, (token, 0)),
                from_tensor(self.out_bf16.next_read(), layout=make_layout((1, q_lora))),
            )


class Rope:
    def __init__(self):
        self.tbl = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((1, VECTOR_SEG)), depth=2
        )
        self.wide = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((1, PAD_SEG)), depth=2
        )
        self.zpad = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, PAD_SEG)))
        self.out = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, VECTOR_SEG)))

    @jit
    def load_table(self, table_gm, token):
        mem_copy(
            self.tbl.next_write(), tile_slice(table_gm, (1, VECTOR_SEG), (token, 0))
        )
        tbl_read = self.tbl.next_read()
        wide_write = self.wide.next_write()
        with vf(mode="simd"):
            value = vload_unpack(tbl_read, 0, unpack_mode=UnpackMode.B16_TO_B32)
            vstore(
                wide_write,
                0,
                vcast(value, dtypes.float32, mask=full_mask()),
                full_mask(),
            )
            vmem_bar(mode="vst_vld")
        return self.wide.next_read()

    @jit
    def rotate(self, z_read, z_offset, sin_read, cos_read, rope_mode):
        with vf(mode="simd"):
            vstore(self.zpad, 0, vload(z_read, z_offset), full_mask())
            vmem_bar(mode="vst_vld")
        if rope_mode == 1:
            with vf(mode="simd"):
                half = update_mask(HALF, elem_bits=32)[0]
                cos_low = vload(cos_read, 0)
                cos_high = vload(cos_read, HALF)
                sin_low = vload(sin_read, 0)
                sin_high = vload(sin_read, HALF)
                (first, second) = vload_deinterleave(self.zpad, 0)
                lower = vsub(
                    vmul(first, cos_low, mask=half),
                    vmul(second, sin_low, mask=half),
                    mask=half,
                )
                upper = vadd(
                    vmul(second, cos_high, mask=half),
                    vmul(first, sin_high, mask=half),
                    mask=half,
                )
                vstore(self.out, 0, lower, half)
                vstore(self.out, HALF, upper, half)
                vmem_bar(mode="vst_vld")
        else:
            with vf(mode="simd"):
                half = update_mask(HALF, elem_bits=32)[0]
                cos_low = vload(cos_read, 0)
                cos_high = vload(cos_read, HALF)
                sin_low = vload(sin_read, 0)
                sin_high = vload(sin_read, HALF)
                first = vload(self.zpad, 0)
                second = vload(self.zpad, HALF)
                lower = vsub(
                    vmul(first, cos_low, mask=half),
                    vmul(second, sin_low, mask=half),
                    mask=half,
                )
                upper = vadd(
                    vmul(second, cos_high, mask=half),
                    vmul(first, sin_high, mask=half),
                    mask=half,
                )
                vstore(self.out, 0, lower, half)
                vstore(self.out, HALF, upper, half)
                vmem_bar(mode="vst_vld")


@jit
def cast_fp8(value):
    return vcast(
        value,
        dtypes.float8_e4m3fn,
        mask=full_mask(),
        rounding=RoundingMode.RN,
        saturate=True,
        reg_layout=RegLayout.ZERO,
    )


@jit
def cast_hif8(value):
    return vcast(
        value,
        dtypes.hifloat8,
        mask=full_mask(),
        rounding=RoundingMode.RNA,
        saturate=True,
        reg_layout=RegLayout.ZERO,
    )


FP32_INF_BITS = 0x7F800000
KR_SMALL = 2.0**-10
KR_EXTREME_BITS = 0x7E800000  # 2**126


class KvChain:
    def __init__(self, rope_active, split=False, parts=1):
        self.parts = parts
        self.row = SplitKRowReader(KVR_MAX, parts) if split else Bf16RowReader(KVR_MAX)
        self.gamma = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((1, KV_LORA)), depth=1
        )
        self.payload = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((1, KVR_MAX)), depth=2
        )
        self.payload_q = RingBuffer(
            MemLoc.UB, dtypes.float8_e4m3fn, make_layout((1, DTILE_MAX)), depth=2
        )
        self.payload_m2 = RingBuffer(
            MemLoc.UB, dtypes.float8_e4m3fn, make_layout((1, KVR_MAX)), depth=2
        )
        self.payload_m3 = RingBuffer(
            MemLoc.UB, dtypes.uint8, make_layout((1, KVR_MAX)), depth=2
        )
        self.scalar = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, 64)))
        self.scale_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, 8)))
        if rope_active:
            self.rope = Rope()

    @jit
    def _latent_root(self, row_read, norm_eps, kr_peak=None, slot=0):
        with vf(mode="simd"):
            one = update_mask(1, elem_bits=32)[0]
            total = vdups(0.0, dtypes.float32, mask=one)
            scaled = vdups(0.0, dtypes.float32, mask=one)
            for segment in range_constexpr(KV_LORA // VECTOR_SEG):
                value = vload(row_read, segment * VECTOR_SEG)
                total = _rms_square_sum(total, value, one)
                scaled = _rms_square_sum(
                    scaled, vmuls(value, RMS_DOWN, mask=full_mask()), one
                )
            root = _rms_root(total, scaled, 1.0 / KV_LORA, norm_eps, one)
            vstore_first(self.scalar, slot, root)
            if const_expr(kr_peak is not None):
                # Integer max of |FP32| bits catches both Inf and NaN before RoPE.
                bits = vreinterpret(
                    vabs(vload(row_read, KV_LORA), mask=full_mask()), dtypes.int32
                )
                vstore_first(kr_peak, 0, vreduce_max(bits, mask=full_mask()))
            vmem_bar(mode="vst_vld")

    @jit
    def _recover_ckv(self, x, source, token, nz, row, norm_eps, cores):
        # The MIX64 BF16 reference retries overflowing finite projections.
        # Keep KR, its pre-RoPE peak and the original denominator on failure.
        bits = from_tensor(self.scalar, dtype=dtypes.int32)
        if is_aiv():
            if cores == 64 and (bits[0, 0] & 0x7FFFFFFF) >= FP32_INF_BITS:
                retry = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, KV_LORA)))
                if const_expr(nz):
                    # NZ source is the byte address immediately after the CKV planes.
                    weight = source - dtypes.int64(x.shape[1]) * (KV_LORA * ITEM_A16)
                else:
                    weight = source
                _replay_projection(
                    x, weight, token, KV_LORA, self.parts, retry, nz, _CKV_MAX_PARTS
                )
                self._latent_root(retry, norm_eps * _REPLAY_DOWN_SQ, slot=1)
                retry_bits = bits[0, 1]
                if retry_bits > 0 and retry_bits < FP32_INF_BITS:
                    with vf(mode="simd"):
                        for offset in range_constexpr(0, KV_LORA, VECTOR_SEG):
                            vstore(row, offset, vload(retry, offset), full_mask())
                        vstore_first(self.scalar, 0, vload_broadcast(self.scalar, 1))
                        vmem_bar(mode="vst_vld")

    @jit
    def _recover_kr(
        self, x, kr_source, token, nz, row, sin, cos, rope_mode, refine=False
    ):
        # ND stores one output per row, NZ packs 16 outputs per input in each plane.
        pack = 16 if const_expr(nz) else 1
        tile = (VECTOR_SEG // pack, VECTOR_SEG * pack)
        if const_expr(nz):
            # Formatted GM tensors only support GM -> L1. Read the four KR planes
            # through their separate, read-only physical address on the overflow path.
            planes = make_tensor(
                make_pointer(dtypes.bfloat16, kr_source, MemLoc.GM),
                make_layout((ROPE_DIM_MAX // pack, x.shape[1] * pack)),
            )
        else:
            planes = kr_source
        first_tile = 0 if const_expr(nz) else KV_LORA // VECTOR_SEG
        weights = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout(tile))
        inputs = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, VECTOR_SEG)))
        acc = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, VECTOR_SEG)))
        saved = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, VECTOR_SEG)))
        with vf(mode="simd"):
            if const_expr(refine):
                vstore(
                    saved, 0, vdups(0.0, dtypes.float32, mask=full_mask()), full_mask()
                )
            else:
                vstore(saved, 0, vload(self.rope.out, 0), full_mask())
            vstore(acc, 0, vdups(0.0, dtypes.float32, mask=full_mask()), full_mask())
            vmem_bar(mode="vst_vld")
        for panel in cannbotdsl.range(0, x.shape[1] // VECTOR_SEG):
            mem_copy(inputs, tile_slice(x, (1, VECTOR_SEG), (token, panel)))
            mem_copy(weights, tile_slice(planes, tile, (first_tile, panel)))
            with vf(mode="simd"):
                mask = full_mask()
                lane = varange(0, dtypes.uint32)
                plane = vshr(lane, 4, mask=mask) if const_expr(nz) else lane
                idx = vadd(
                    lane, vmuls(plane, (VECTOR_SEG - 1) * pack, mask=mask), mask=mask
                )
                if const_expr(refine):
                    part = vload(acc, 0)
                    error = vload(saved, 0)
                else:
                    part = vdups(0.0, dtypes.float32, mask=mask)
                    error = part
                for k in cannbotdsl.range(0, VECTOR_SEG):
                    a = vcast(vload_broadcast(inputs, k), dtypes.float32, mask=mask)
                    b = vcast(
                        vgather(weights, idx, mask=mask), dtypes.float32, mask=mask
                    )
                    if const_expr(refine):
                        product = vmul(a, b, mask=mask)
                        updated = vadd(part, product, mask=mask)
                        error = vadd(
                            error, _sum_residual(part, product, updated), mask=mask
                        )
                        part = updated
                    else:
                        product = vmul(
                            vmuls(a, RMS_DOWN, mask=mask),
                            vmuls(b, RMS_DOWN, mask=mask),
                            mask=mask,
                        )
                        part = vadd(part, product, mask=mask)
                    idx = vadds(idx, pack, mask=mask)
                if const_expr(refine):
                    vstore(acc, 0, part, mask)
                    vstore(saved, 0, error, mask)
                else:
                    vstore(acc, 0, vadd(vload(acc, 0), part, mask=mask), mask)
                vmem_bar(mode="vst_vld")
        if const_expr(refine):
            with vf(mode="simd"):
                mask = full_mask()
                original = vload(row, KV_LORA)
                corrected = vadd(vload(acc, 0), vload(saved, 0), mask=mask)
                rounded = vcast(
                    corrected, dtypes.bfloat16, mask=mask, rounding=RoundingMode.RN
                )
                value = vcast(rounded, dtypes.float32, mask=mask)
                valid = vlt(
                    vreinterpret(vabs(value, mask=mask), dtypes.int32),
                    vdups(FP32_INF_BITS, dtypes.int32, mask=mask),
                    mask=mask,
                )
                value = vselect(value, original, cond_mask=valid)
                small = vlt(
                    vabs(original, mask=mask),
                    vdups(KR_SMALL, dtypes.float32, mask=mask),
                    mask=mask,
                )
                vstore(acc, 0, vselect(value, original, cond_mask=small), mask)
                vmem_bar(mode="vst_vld")
            self.rope.rotate(acc, 0, sin, cos, rope_mode)
        else:
            self._restore_kr(row, acc, saved, sin, cos, rope_mode)

    @jit
    def _restore_kr(self, row, acc, saved, sin, cos, rope_mode):
        # Restore the exponent only after rotation. Keep the original result of every finite pair.
        self.rope.rotate(acc, 0, sin, cos, rope_mode)
        step, gap = 1, HALF
        if rope_mode == 1:
            step, gap = 2, 1
        with vf(mode="simd"):
            mask = full_mask()
            bits = vreinterpret(vabs(vload(row, KV_LORA), mask=mask), dtypes.int32)
            pair = vbitwise_and(
                varange(0, dtypes.uint32),
                vdups(HALF - 1, dtypes.uint32, mask=mask),
                mask=mask,
            )
            first = vmuls(pair, dtypes.uint32(step), mask=mask)
            second = vadds(first, dtypes.uint32(gap), mask=mask)
            peak = vmax(vgather_reg(bits, first), vgather_reg(bits, second), mask=mask)
            old, scaled = vload(saved, 0), vload(self.rope.out, 0)
            limit = vdups(FP32_INF_BITS, dtypes.int32, mask=mask)
            valid = vlt(
                vreinterpret(vabs(scaled, mask=mask), dtypes.int32), limit, mask=mask
            )
            restored = vmuls(vmuls(scaled, RMS_UP, mask=mask), RMS_UP, mask=mask)
            fixed = vselect(restored, old, cond_mask=valid)
            vstore(
                self.rope.out,
                0,
                vselect(old, fixed, cond_mask=vlt(peak, limit, mask=mask)),
                mask,
            )
            vmem_bar(mode="vst_vld")

    @jit
    def _pack_payload(
        self,
        payload_write,
        row_read,
        gamma_read,
        kr_read,
        kr_offset,
        kvr_scale,
        rope_dim,
    ):
        with vf(mode="simd"):
            kr_mask = update_mask(rope_dim, elem_bits=32)[0]
            divisor = vload_broadcast(self.scalar, 0)
            for segment in range_constexpr(KV_LORA // VECTOR_SEG):
                value = vload(row_read, segment * VECTOR_SEG)
                normalized = vdiv(value, divisor, mask=full_mask(), precision_mode=True)
                normalized = vmul(
                    normalized,
                    vload(gamma_read, segment * VECTOR_SEG),
                    mask=full_mask(),
                )
                normalized = vmuls(normalized, kvr_scale, mask=full_mask())
                vstore_pack(
                    payload_write,
                    segment * VECTOR_SEG,
                    vcast(
                        normalized,
                        dtypes.bfloat16,
                        mask=full_mask(),
                        rounding=RoundingMode.RN,
                    ),
                    full_mask(),
                    pack_mode=PackMode.B32_TO_B16,
                )
            kr_value = vload(kr_read, kr_offset)
            vstore_pack(
                payload_write,
                KV_LORA,
                vcast(
                    kr_value,
                    dtypes.bfloat16,
                    mask=full_mask(),
                    rounding=RoundingMode.RN,
                    saturate=True,
                ),
                kr_mask,
                pack_mode=PackMode.B32_TO_B16,
            )
            vmem_bar(mode="vst_vld")

    @jit
    def _quant_pack_payload(
        self,
        payload_write,
        row_read,
        gamma_read,
        kr_read,
        kr_offset,
        kvr_scale,
        rope_dim,
    ):
        kr_view = from_tensor(
            payload_write,
            dtype=dtypes.bfloat16,
            layout=make_layout((1, (DTILE_MAX - KV_BYTES) // 2)),
            offset=KV_BYTES,
        )
        tail_low = from_tensor(
            payload_write,
            dtype=dtypes.float32,
            layout=make_layout((1, GROUPS)),
            offset=KV_BYTES,
        )
        tail_high = from_tensor(
            payload_write,
            dtype=dtypes.float32,
            layout=make_layout((1, GROUPS)),
            offset=KV_BYTES + 2 * ROPE_DIM_MAX,
        )
        with vf(mode="simd"):
            one = update_mask(1, elem_bits=32)[0]
            limit = vdups(FP8_MAX, dtypes.float32, mask=one)
            divisor = vload_broadcast(self.scalar, 0)
            for g in range_constexpr(GROUPS):
                # Keep exactly one 128-element group's two FP32 segments.
                # The group maximum and encoding use the same normalization;
                # capture divisor before scalar[0] becomes the first descale.
                normalized0 = vdiv(
                    vload(row_read, g * GROUP_SIZE),
                    divisor,
                    mask=full_mask(),
                    precision_mode=True,
                )
                normalized0 = vmul(
                    normalized0, vload(gamma_read, g * GROUP_SIZE), mask=full_mask()
                )
                normalized0 = vmuls(normalized0, kvr_scale, mask=full_mask())
                normalized1 = vdiv(
                    vload(row_read, g * GROUP_SIZE + VECTOR_SEG),
                    divisor,
                    mask=full_mask(),
                    precision_mode=True,
                )
                normalized1 = vmul(
                    normalized1,
                    vload(gamma_read, g * GROUP_SIZE + VECTOR_SEG),
                    mask=full_mask(),
                )
                normalized1 = vmuls(normalized1, kvr_scale, mask=full_mask())
                g_amax = vdups(GROUP_AMAX_FLOOR, dtypes.float32, mask=one)
                for s in range_constexpr(GROUP_SIZE // VECTOR_SEG):
                    normalized = normalized0 if const_expr(s == 0) else normalized1
                    g_amax = _merge_amax(
                        g_amax,
                        vreduce_max(
                            vabs(normalized, mask=full_mask()), mask=full_mask()
                        ),
                        mask=one,
                    )
                g_descale = vdiv(g_amax, limit, mask=one, precision_mode=True)
                vstore_first(self.scalar, g, g_descale)
                # g_descale only has lane 0 active; encoding needs a broadcast.
                descale = vdup(g_descale, mask=full_mask())
                for s in range_constexpr(GROUP_SIZE // VECTOR_SEG):
                    normalized = normalized0 if const_expr(s == 0) else normalized1
                    quantized = vdiv(
                        normalized, descale, mask=full_mask(), precision_mode=True
                    )
                    vstore_pack(
                        payload_write,
                        g * GROUP_SIZE + s * VECTOR_SEG,
                        cast_fp8(quantized),
                        full_mask(),
                        pack_mode=PackMode.B32_TO_B8,
                    )
            vmem_bar(mode="vst_vld")
            descale_vec = vload(self.scalar, 0)
            mask4 = update_mask(GROUPS, elem_bits=32)[0]
            if const_expr(isinstance(rope_dim, int)):
                if rope_dim == 0:
                    vstore(tail_low, 0, descale_vec, mask4)
                else:
                    vstore(tail_high, 0, descale_vec, mask4)
            else:
                mask_dr0 = update_mask(
                    (ROPE_DIM_MAX - rope_dim) // ROPE_DIM_MAX * GROUPS, elem_bits=32
                )[0]
                vstore(tail_high, 0, descale_vec, mask4)
                vstore(tail_low, 0, descale_vec, mask_dr0)
            if rope_dim != 0:
                kr_mask = update_mask(rope_dim, elem_bits=32)[0]
                kr_value = vload(kr_read, kr_offset)
                vstore_pack(
                    kr_view,
                    0,
                    vcast(
                        kr_value,
                        dtypes.bfloat16,
                        mask=full_mask(),
                        rounding=RoundingMode.RN,
                        saturate=True,
                    ),
                    kr_mask,
                    pack_mode=PackMode.B32_TO_B16,
                )
            vmem_bar(mode="vst_vld")

    @jit
    def _scale_pack_payload(
        self,
        payload_write,
        row_read,
        gamma_read,
        kr_read,
        kr_offset,
        kvr_scale,
        rope_dim,
        scale_read,
        hif8=False,
    ):
        # The pack instruction takes an 8-bit FP register; preserve the HiF8 encoding bit for bit.
        with vf(mode="simd"):
            divisor = vload_broadcast(self.scalar, 0)
            scale_vec = vload_broadcast(scale_read, 0)
            for segment in range_constexpr(KV_LORA // VECTOR_SEG):
                value = vload(row_read, segment * VECTOR_SEG)
                normalized = vdiv(value, divisor, mask=full_mask(), precision_mode=True)
                normalized = vmul(
                    normalized,
                    vload(gamma_read, segment * VECTOR_SEG),
                    mask=full_mask(),
                )
                normalized = vmuls(normalized, kvr_scale, mask=full_mask())
                scaled = vmul(normalized, scale_vec, mask=full_mask())
                vstore_pack(
                    payload_write,
                    segment * VECTOR_SEG,
                    (
                        vreinterpret(cast_hif8(scaled), dtypes.float8_e4m3fn)
                        if const_expr(hif8)
                        else cast_fp8(scaled)
                    ),
                    full_mask(),
                    pack_mode=PackMode.B32_TO_B8,
                )
            kr_mask = update_mask(rope_dim, elem_bits=32)[0]
            kr_value = vload(kr_read, kr_offset)
            kr_scaled = vmul(kr_value, scale_vec, mask=full_mask())
            vstore_pack(
                payload_write,
                KV_LORA,
                (
                    vreinterpret(cast_hif8(kr_scaled), dtypes.float8_e4m3fn)
                    if const_expr(hif8)
                    else cast_fp8(kr_scaled)
                ),
                kr_mask,
                pack_mode=PackMode.B32_TO_B8,
            )
            vmem_bar(mode="vst_vld")

    @jit
    def process_rows(
        self,
        ws_raw,
        gamma_gm,
        cache,
        cache_index,
        scale_gm,
        kvr,
        norm_eps,
        kvr_scale,
        start,
        stride,
        rows,
        cache_mode,
        x,
        wkva_source,
        nz,
    ):
        row_tiler = make_tiler((1, kvr), alignment=(1, VECTOR_SEG))
        rope_dim = kvr - KV_LORA
        is_hif8_quant = scale_gm is not None and cache.dtype == dtypes.uint8
        is_fp8_tensor_quant = scale_gm is not None and (not is_hif8_quant)
        is_fp8_group_quant = scale_gm is None and cache.dtype == dtypes.float8_e4m3fn
        mem_copy(self.gamma.next_write(), tile_slice(gamma_gm, (1, KV_LORA), (0, 0)))
        gamma_read = self.gamma.next_read()
        scale_read = self.scale_ub
        if is_fp8_tensor_quant or is_hif8_quant:
            scale_2d = scale_gm.view((1, 1))
            mem_copy(
                tile_slice(self.scale_ub, (1, 1), (0, 0)),
                tile_slice(scale_2d, (1, 1), (0, 0)),
            )
        for token in cannbotdsl.range(start, rows, stride):
            row_read = self.row.read(ws_raw, kvr, token)
            self._latent_root(row_read, norm_eps)
            if const_expr(cache.dtype == dtypes.bfloat16):
                self._recover_ckv(x, wkva_source, token, nz, row_read, norm_eps, stride)
            if is_hif8_quant:
                payload_write = self.payload_m3.next_write()
                self._scale_pack_payload(
                    payload_write,
                    row_read,
                    gamma_read,
                    row_read,
                    KV_LORA,
                    kvr_scale,
                    rope_dim,
                    scale_read,
                    hif8=True,
                )
                payload_read = self.payload_m3.next_read()
                write_quantized_cache_row(
                    cache, cache_index, payload_read, token, kvr, cache_mode
                )
            elif is_fp8_tensor_quant:
                payload_write = self.payload_m2.next_write()
                self._scale_pack_payload(
                    payload_write,
                    row_read,
                    gamma_read,
                    row_read,
                    KV_LORA,
                    kvr_scale,
                    rope_dim,
                    scale_read,
                )
                payload_read = self.payload_m2.next_read()
                write_quantized_cache_row(
                    cache, cache_index, payload_read, token, kvr, cache_mode
                )
            elif is_fp8_group_quant:
                payload_write = self.payload_q.next_write()
                self._quant_pack_payload(
                    payload_write,
                    row_read,
                    gamma_read,
                    row_read,
                    KV_LORA,
                    kvr_scale,
                    rope_dim,
                )
                payload_read = self.payload_q.next_read()
                write_cache_row_group_fp8(
                    cache, cache_index, payload_read, token, rope_dim
                )
            else:
                payload_write = self.payload.next_write()
                self._pack_payload(
                    payload_write,
                    row_read,
                    gamma_read,
                    row_read,
                    KV_LORA,
                    kvr_scale,
                    rope_dim,
                )
                payload_read = self.payload.next_read()
                write_cache_row(
                    cache, cache_index, payload_read, token, row_tiler, cache_mode
                )

    @jit
    def process_rows_rope(
        self,
        ws_raw,
        gamma_gm,
        cache,
        cache_index,
        rope_sin,
        rope_cos,
        rope_mode,
        scale_gm,
        kvr,
        norm_eps,
        kvr_scale,
        start,
        stride,
        rows,
        cache_mode,
        x,
        kr_source,
        nz,
    ):
        row_tiler = make_tiler((1, kvr), alignment=(1, VECTOR_SEG))
        rope_dim = kvr - KV_LORA
        is_hif8_quant = scale_gm is not None and cache.dtype == dtypes.uint8
        is_fp8_tensor_quant = scale_gm is not None and (not is_hif8_quant)
        is_fp8_group_quant = scale_gm is None and cache.dtype == dtypes.float8_e4m3fn
        # Modes 0/1 have no scale input. Reuse its slot for the KR overflow check.
        kr_peak = (
            from_tensor(self.scale_ub, dtype=dtypes.int32)
            if const_expr(scale_gm is None)
            else None
        )
        mem_copy(self.gamma.next_write(), tile_slice(gamma_gm, (1, KV_LORA), (0, 0)))
        gamma_read = self.gamma.next_read()
        scale_read = self.scale_ub
        if is_fp8_tensor_quant or is_hif8_quant:
            scale_2d = scale_gm.view((1, 1))
            mem_copy(
                tile_slice(self.scale_ub, (1, 1), (0, 0)),
                tile_slice(scale_2d, (1, 1), (0, 0)),
            )
        for token in cannbotdsl.range(start, rows, stride):
            row_read = self.row.read(ws_raw, kvr, token)
            self._latent_root(row_read, norm_eps, kr_peak)
            if const_expr(cache.dtype == dtypes.bfloat16):
                self._recover_ckv(x, kr_source, token, nz, row_read, norm_eps, stride)
            sin_read = self.rope.load_table(rope_sin, token)
            cos_read = self.rope.load_table(rope_cos, token)
            self.rope.rotate(row_read, KV_LORA, sin_read, cos_read, rope_mode)
            if const_expr(kr_peak is not None):
                # Guard the replay on device. NZ mode 0 keeps the original
                # fast path. Avoid a host scalar read during graph capture.
                if const_expr(not nz or is_fp8_group_quant):
                    with vf(mode="simd"):
                        mask = full_mask()
                        trig = vmax(
                            vabs(vload(sin_read, 0), mask=mask),
                            vabs(vload(cos_read, 0), mask=mask),
                            mask=mask,
                        )
                        small = vlt(
                            vabs(vload(row_read, KV_LORA), mask=mask),
                            vdups(KR_SMALL, dtypes.float32, mask=mask),
                            mask=mask,
                        )
                        peak = vreduce_max(vreinterpret(trig, dtypes.int32), mask=mask)
                        vstore_first(kr_peak, 1, peak)
                        hit = vselect(
                            vdups(1, dtypes.int32, mask=mask),
                            vdups(0, dtypes.int32, mask=mask),
                            cond_mask=small,
                        )
                        vstore_first(kr_peak, 2, vreduce_max(hit, mask=mask))
                        vmem_bar(mode="vst_vld")
                if is_aiv():
                    if kr_peak[0, 0] >= FP32_INF_BITS:
                        self._recover_kr(
                            x,
                            kr_source,
                            token,
                            nz,
                            row_read,
                            sin_read,
                            cos_read,
                            rope_mode,
                        )
                    elif const_expr(not nz or is_fp8_group_quant):
                        if (
                            kr_peak[0, 1] >= KR_EXTREME_BITS
                            and kr_peak[0, 1] < FP32_INF_BITS
                            and kr_peak[0, 2] != 0
                        ):
                            self._recover_kr(
                                x,
                                kr_source,
                                token,
                                nz,
                                row_read,
                                sin_read,
                                cos_read,
                                rope_mode,
                                True,
                            )
            if is_hif8_quant:
                payload_write = self.payload_m3.next_write()
                self._scale_pack_payload(
                    payload_write,
                    row_read,
                    gamma_read,
                    self.rope.out,
                    0,
                    kvr_scale,
                    rope_dim,
                    scale_read,
                    hif8=True,
                )
                payload_read = self.payload_m3.next_read()
                write_quantized_cache_row(
                    cache, cache_index, payload_read, token, kvr, cache_mode
                )
            elif is_fp8_tensor_quant:
                payload_write = self.payload_m2.next_write()
                self._scale_pack_payload(
                    payload_write,
                    row_read,
                    gamma_read,
                    self.rope.out,
                    0,
                    kvr_scale,
                    rope_dim,
                    scale_read,
                )
                payload_read = self.payload_m2.next_read()
                write_quantized_cache_row(
                    cache, cache_index, payload_read, token, kvr, cache_mode
                )
            elif is_fp8_group_quant:
                payload_write = self.payload_q.next_write()
                self._quant_pack_payload(
                    payload_write,
                    row_read,
                    gamma_read,
                    self.rope.out,
                    0,
                    kvr_scale,
                    rope_dim,
                )
                payload_read = self.payload_q.next_read()
                write_cache_row_group_fp8(
                    cache, cache_index, payload_read, token, rope_dim
                )
            else:
                payload_write = self.payload.next_write()
                self._pack_payload(
                    payload_write,
                    row_read,
                    gamma_read,
                    self.rope.out,
                    0,
                    kvr_scale,
                    rope_dim,
                )
                payload_read = self.payload.next_read()
                write_cache_row(
                    cache, cache_index, payload_read, token, row_tiler, cache_mode
                )


class QHeadBatch:
    def __init__(self, head_batch=ROPE_HEAD_BATCH):
        self.batch_heads = head_batch
        self.src = RingBuffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout((self.batch_heads, VECTOR_SEG)),
            depth=2,
        )
        self.dst = RingBuffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout((self.batch_heads, VECTOR_SEG)),
            depth=2,
        )
        self.zpad = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((self.batch_heads, PAD_SEG))
        )
        self.rope = Rope()

    @jit
    def process_rows_rope(
        self,
        q_proj,
        q2d,
        rope_sin,
        rope_cos,
        rope_mode,
        heads,
        nope_dim,
        head_dim,
        kvr,
        start,
        stride,
        rows,
    ):
        groups = heads // self.batch_heads
        for item in cannbotdsl.range(start, rows * groups, stride):
            token = item // groups
            group = item % groups
            src_heads = q_proj[token : token + 1, 0 : heads * head_dim].view(
                (heads, head_dim)
            )
            dst_heads = q2d[token : token + 1, 0 : heads * kvr].view((heads, kvr))
            sin_read = self.rope.load_table(rope_sin, token)
            cos_read = self.rope.load_table(rope_cos, token)
            source = tile_slice(
                src_heads,
                (self.batch_heads, VECTOR_SEG),
                (group, nope_dim // VECTOR_SEG),
            )
            mem_copy(self.src.next_write(), source)
            src_read = self.src.next_read()
            with vf(mode="simd"):
                zero = vdups(0.0, dtypes.float32, mask=full_mask())
                for head in range_constexpr(self.batch_heads):
                    value = vload_unpack(
                        src_read, head * VECTOR_SEG, unpack_mode=UnpackMode.B16_TO_B32
                    )
                    vstore(
                        self.zpad,
                        head * PAD_SEG,
                        vcast(value, dtypes.float32, mask=full_mask()),
                        full_mask(),
                    )
                    vstore(self.zpad, head * PAD_SEG + VECTOR_SEG, zero, full_mask())
                vmem_bar(mode="vst_vld")
            dst_write = self.dst.next_write()
            if rope_mode == 1:
                with vf(mode="simd"):
                    half = update_mask(HALF, elem_bits=32)[0]
                    cos_low = vload(cos_read, 0)
                    cos_high = vload(cos_read, HALF)
                    sin_low = vload(sin_read, 0)
                    sin_high = vload(sin_read, HALF)
                    for head in range_constexpr(self.batch_heads):
                        (first, second) = vload_deinterleave(self.zpad, head * PAD_SEG)
                        lower = vsub(
                            vmul(first, cos_low, mask=half),
                            vmul(second, sin_low, mask=half),
                            mask=half,
                        )
                        upper = vadd(
                            vmul(second, cos_high, mask=half),
                            vmul(first, sin_high, mask=half),
                            mask=half,
                        )
                        vstore_pack(
                            dst_write,
                            head * VECTOR_SEG,
                            vcast(
                                lower,
                                dtypes.bfloat16,
                                mask=half,
                                rounding=RoundingMode.RN,
                            ),
                            half,
                            pack_mode=PackMode.B32_TO_B16,
                        )
                        vstore_pack(
                            dst_write,
                            head * VECTOR_SEG + HALF,
                            vcast(
                                upper,
                                dtypes.bfloat16,
                                mask=half,
                                rounding=RoundingMode.RN,
                            ),
                            half,
                            pack_mode=PackMode.B32_TO_B16,
                        )
                    vmem_bar(mode="vst_vld")
            else:
                with vf(mode="simd"):
                    half = update_mask(HALF, elem_bits=32)[0]
                    cos_low = vload(cos_read, 0)
                    cos_high = vload(cos_read, HALF)
                    sin_low = vload(sin_read, 0)
                    sin_high = vload(sin_read, HALF)
                    for head in range_constexpr(self.batch_heads):
                        first = vload(self.zpad, head * PAD_SEG)
                        second = vload(self.zpad, head * PAD_SEG + HALF)
                        lower = vsub(
                            vmul(first, cos_low, mask=half),
                            vmul(second, sin_low, mask=half),
                            mask=half,
                        )
                        upper = vadd(
                            vmul(second, cos_high, mask=half),
                            vmul(first, sin_high, mask=half),
                            mask=half,
                        )
                        vstore_pack(
                            dst_write,
                            head * VECTOR_SEG,
                            vcast(
                                lower,
                                dtypes.bfloat16,
                                mask=half,
                                rounding=RoundingMode.RN,
                            ),
                            half,
                            pack_mode=PackMode.B32_TO_B16,
                        )
                        vstore_pack(
                            dst_write,
                            head * VECTOR_SEG + HALF,
                            vcast(
                                upper,
                                dtypes.bfloat16,
                                mask=half,
                                rounding=RoundingMode.RN,
                            ),
                            half,
                            pack_mode=PackMode.B32_TO_B16,
                        )
                    vmem_bar(mode="vst_vld")
            destination = tile_slice(
                dst_heads,
                (self.batch_heads, VECTOR_SEG),
                (group, KV_LORA // VECTOR_SEG),
            )
            _store_head_rows(
                destination, self.dst.next_read(), self.batch_heads, VECTOR_SEG
            )


class QTailCopy:
    def __init__(
        self,
        rope_active,
        input_dtype=dtypes.float32,
        batch_capable=False,
        head_batch=ROPE_HEAD_BATCH,
    ):
        self.bf16_input = input_dtype == dtypes.bfloat16
        self.batch_capable = batch_capable
        self.head_batch_size = head_batch
        if batch_capable:
            self.head_batch = QHeadBatch(head_batch)
        self.src = RingBuffer(
            MemLoc.UB, input_dtype, make_layout((1, VECTOR_SEG)), depth=2
        )
        if self.bf16_input:
            self.fp32_source = Buffer(
                MemLoc.UB, dtypes.float32, make_layout((1, VECTOR_SEG))
            )
        self.dst = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((1, VECTOR_SEG)), depth=2
        )
        if rope_active:
            self.rope = Rope()

    @jit
    def load_source(self, q_proj, token, src_col):
        mem_copy(
            self.src.next_write(),
            tile_slice(q_proj, (1, VECTOR_SEG), (token, src_col // VECTOR_SEG)),
        )
        return self.src.next_read()

    @jit
    def process_rows(
        self, q_proj, q2d, heads, nope_dim, head_dim, kvr, start, stride, rows
    ):
        for item in cannbotdsl.range(start, rows * heads, stride):
            token = item // heads
            head = item % heads
            src_col = head * head_dim + nope_dim
            dst_col = head * kvr + KV_LORA
            src_read = self.load_source(q_proj, token, src_col)
            dst_write = self.dst.next_write()
            if self.bf16_input:
                with vf(mode="simd"):
                    value = vcast(
                        vload_unpack(src_read, 0, unpack_mode=UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=full_mask(),
                    )
                    vstore_pack(
                        dst_write,
                        0,
                        vcast(
                            value,
                            dtypes.bfloat16,
                            mask=full_mask(),
                            rounding=RoundingMode.RN,
                        ),
                        full_mask(),
                        pack_mode=PackMode.B32_TO_B16,
                    )
                    vmem_bar(mode="vst_vld")
            else:
                with vf(mode="simd"):
                    value = vload(src_read, 0)
                    vstore_pack(
                        dst_write,
                        0,
                        vcast(
                            value,
                            dtypes.bfloat16,
                            mask=full_mask(),
                            rounding=RoundingMode.RN,
                        ),
                        full_mask(),
                        pack_mode=PackMode.B32_TO_B16,
                    )
                    vmem_bar(mode="vst_vld")
            mem_copy(
                tile_slice(q2d, (1, VECTOR_SEG), (token, dst_col // VECTOR_SEG)),
                self.dst.next_read(),
            )

    @jit
    def process_rows_rope(
        self,
        q_proj,
        q2d,
        rope_sin,
        rope_cos,
        rope_mode,
        heads,
        nope_dim,
        head_dim,
        kvr,
        start,
        stride,
        rows,
    ):
        if self.batch_capable:
            if (
                heads % self.head_batch_size == 0
                and rows * (heads // self.head_batch_size) >= stride
            ):
                self.head_batch.process_rows_rope(
                    q_proj,
                    q2d,
                    rope_sin,
                    rope_cos,
                    rope_mode,
                    heads,
                    nope_dim,
                    head_dim,
                    kvr,
                    start,
                    stride,
                    rows,
                )
            else:
                self.process_rows_rope_scalar(
                    q_proj,
                    q2d,
                    rope_sin,
                    rope_cos,
                    rope_mode,
                    heads,
                    nope_dim,
                    head_dim,
                    kvr,
                    start,
                    stride,
                    rows,
                )
        else:
            self.process_rows_rope_scalar(
                q_proj,
                q2d,
                rope_sin,
                rope_cos,
                rope_mode,
                heads,
                nope_dim,
                head_dim,
                kvr,
                start,
                stride,
                rows,
            )

    @jit
    def process_rows_rope_scalar(
        self,
        q_proj,
        q2d,
        rope_sin,
        rope_cos,
        rope_mode,
        heads,
        nope_dim,
        head_dim,
        kvr,
        start,
        stride,
        rows,
    ):
        for item in cannbotdsl.range(start, rows * heads, stride):
            token = item // heads
            head = item % heads
            sin_read = self.rope.load_table(rope_sin, token)
            cos_read = self.rope.load_table(rope_cos, token)
            src_col = head * head_dim + nope_dim
            dst_col = head * kvr + KV_LORA
            src_read = self.load_source(q_proj, token, src_col)
            if self.bf16_input:
                with vf(mode="simd"):
                    value = vload_unpack(src_read, 0, unpack_mode=UnpackMode.B16_TO_B32)
                    vstore(
                        self.fp32_source,
                        0,
                        vcast(value, dtypes.float32, mask=full_mask()),
                        full_mask(),
                    )
                    vmem_bar(mode="vst_vld")
                self.rope.rotate(self.fp32_source, 0, sin_read, cos_read, rope_mode)
            else:
                self.rope.rotate(src_read, 0, sin_read, cos_read, rope_mode)
            dst_write = self.dst.next_write()
            with vf(mode="simd"):
                value = vload(self.rope.out, 0)
                vstore_pack(
                    dst_write,
                    0,
                    vcast(
                        value,
                        dtypes.bfloat16,
                        mask=full_mask(),
                        rounding=RoundingMode.RN,
                    ),
                    full_mask(),
                    pack_mode=PackMode.B32_TO_B16,
                )
                vmem_bar(mode="vst_vld")
            mem_copy(
                tile_slice(q2d, (1, VECTOR_SEG), (token, dst_col // VECTOR_SEG)),
                self.dst.next_read(),
            )


class QFpTailCopy:
    def __init__(self, rope_active):
        self.src = RingBuffer(
            MemLoc.UB, dtypes.bfloat16, make_layout((1, VECTOR_SEG)), depth=2
        )
        self.fp32_source = Buffer(
            MemLoc.UB, dtypes.float32, make_layout((1, VECTOR_SEG))
        )
        self.tail = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((1, VECTOR_SEG)), depth=2
        )
        if rope_active:
            self.rope = Rope()

    @jit
    def load_source(self, q_proj, token, head, head_dim, nope_dim):
        col = head * head_dim + nope_dim
        mem_copy(
            self.src.next_write(),
            tile_slice(q_proj, (1, VECTOR_SEG), (token, col // VECTOR_SEG)),
        )
        src_read = self.src.next_read()
        with vf(mode="simd"):
            value = vload_unpack(src_read, 0, unpack_mode=UnpackMode.B16_TO_B32)
            vstore(
                self.fp32_source,
                0,
                vcast(value, dtypes.float32, mask=full_mask()),
                full_mask(),
            )
            vmem_bar(mode="vst_vld")

    @jit
    def _store_tail(self, tail_write, q_fp2d, token, head, kvr):
        with vf(mode="simd"):
            vstore(tail_write, 0, vload(self.rope.out, 0), full_mask())
            vmem_bar(mode="vst_vld")
        mem_copy(
            tile_slice(
                q_fp2d,
                (1, VECTOR_SEG),
                (token, (head * kvr + KV_LORA) // VECTOR_SEG),
            ),
            self.tail.next_read(),
        )

    @jit
    def copy_row(self, q_proj, q_fp2d, nope_dim, head_dim, kvr, token, head):
        self.load_source(q_proj, token, head, head_dim, nope_dim)
        if kvr != 512:
            tail_write = self.tail.next_write()
            with vf(mode="simd"):
                vstore(tail_write, 0, vload(self.fp32_source, 0), full_mask())
                vmem_bar(mode="vst_vld")
            mem_copy(
                tile_slice(
                    q_fp2d,
                    (1, VECTOR_SEG),
                    (token, (head * kvr + KV_LORA) // VECTOR_SEG),
                ),
                self.tail.next_read(),
            )

    @jit
    def process_rows(
        self, q_proj, q_fp2d, heads, nope_dim, head_dim, kvr, start, stride, rows
    ):
        if rows < stride and rows * heads <= (heads - 1) * stride:
            for item in cannbotdsl.range(start, rows * heads, stride):
                self.copy_row(
                    q_proj, q_fp2d, nope_dim, head_dim, kvr, item // heads, item % heads
                )
        else:
            for token in cannbotdsl.range(start, rows, stride):
                for head in cannbotdsl.range(0, heads):
                    self.copy_row(q_proj, q_fp2d, nope_dim, head_dim, kvr, token, head)

    @jit
    def process_rows_rope(
        self,
        q_proj,
        q_fp2d,
        rope_sin,
        rope_cos,
        rope_mode,
        heads,
        nope_dim,
        head_dim,
        kvr,
        start,
        stride,
        rows,
    ):
        if rows < stride and rows * heads <= (heads - 1) * stride:
            # Small token counts otherwise leave most AIVs idle. Keep each
            # sin/cos pair and its consumer on one owner; large T retains the
            # original per-token table reuse across all heads.
            for item in cannbotdsl.range(start, rows * heads, stride):
                token = item // heads
                head = item % heads
                sin_read = self.rope.load_table(rope_sin, token)
                cos_read = self.rope.load_table(rope_cos, token)
                self.load_source(q_proj, token, head, head_dim, nope_dim)
                if kvr != 512:
                    self.rope.rotate(self.fp32_source, 0, sin_read, cos_read, rope_mode)
                    self._store_tail(self.tail.next_write(), q_fp2d, token, head, kvr)
        else:
            for token in cannbotdsl.range(start, rows, stride):
                sin_read = self.rope.load_table(rope_sin, token)
                cos_read = self.rope.load_table(rope_cos, token)
                for head in cannbotdsl.range(0, heads):
                    self.load_source(q_proj, token, head, head_dim, nope_dim)
                    if kvr != 512:
                        self.rope.rotate(
                            self.fp32_source, 0, sin_read, cos_read, rope_mode
                        )
                        self._store_tail(
                            self.tail.next_write(), q_fp2d, token, head, kvr
                        )


@jit
def _merge_amax(left, right, mask):
    # vreduce_max propagates a NaN within a segment. Preserve it across
    # segment, head, window and core boundaries used for the public scale.
    peak = vmax(left, right, mask=mask)
    peak = vselect(peak, left, cond_mask=veq(left, left, mask=mask))
    return vselect(peak, right, cond_mask=veq(right, right, mask=mask))


@jit
def _q_tile_amax(values, start, count):
    # Accumulate independent lanes before a single horizontal reduction. A NaN
    # in any segment must survive later finite segments for the public scale.
    mask = full_mask()
    peak = vdups(0.0, dtypes.float32, mask=mask)
    nan = vdups(0.0, dtypes.float32, mask=mask)
    for off in cannbotdsl.range(0, count, VECTOR_SEG):
        value = vload(values, start + off)
        peak = vmax(peak, vabs(value, mask=mask), mask=mask)
        nan = vselect(nan, value, cond_mask=veq(value, value, mask=mask))
    return vreduce_max(vadd(peak, nan, mask=mask), mask=mask)


@jit
def _encode_fp32_q_row(values, payload, scales, row, width):
    one = update_mask(1, elem_bits=32)[0]
    mask = full_mask()
    zero = vdups(0.0, dtypes.float32, mask=mask)
    amax = _q_tile_amax(values, row * width, width)
    limit = vdups(FP8_MAX, dtypes.float32, mask=one)
    # If a normal peak produces a subnormal FP32 scale, avoid feeding
    # that scale to Div. Encode as (Q / peak) * 448 instead.
    tiny = vlt(amax, vdups(FP8_NORMAL_PEAK, dtypes.float32, mask=one), mask=one)
    ones = vdups(1.0, dtypes.float32, mask=one)
    # Work in units of 2**-126. Round a coarse quotient to a multiple of
    # 2**-15 so its product with 448 is exact. Divide only the residual
    # before rounding at 1.0 (ULP 2**-23), avoiding double rounding.
    small_peak = vselect(amax, vdups(0.0, dtypes.float32, mask=one), cond_mask=tiny)
    scaled = vmuls(small_peak, FP32_NORMAL_RECIP, mask=one)
    guess = vmuls(scaled, 1.0 / FP8_MAX, mask=one)
    high = vadds(vadds(guess, 256.0, mask=one), -256.0, mask=one)
    rem = vsub(scaled, vmuls(high, FP8_MAX, mask=one), mask=one)
    numerator = vselect(rem, amax, cond_mask=tiny)
    scale = vdiv(numerator, limit, mask=one, precision_mode=True)
    biased = vadd(vadd(ones, high, mask=one), scale, mask=one)
    mantissa = vsub(
        vreinterpret(biased, dtypes.int32), vreinterpret(ones, dtypes.int32), mask=one
    )
    bits = vselect(mantissa, vreinterpret(scale, dtypes.int32), cond_mask=tiny)
    vstore_first(scales, row * SCALE_ROW_FLOATS, vreinterpret(bits, dtypes.float32))
    denom = vselect(amax, scale, cond_mask=tiny)
    gain = vdup(vselect(limit, ones, cond_mask=tiny), mask=mask)
    is_zero = veq(vdup(amax, mask=mask), zero, mask=mask)
    denominator = vselect(
        vdups(1.0, dtypes.float32, mask=mask), vdup(denom, mask=mask), cond_mask=is_zero
    )
    for offset in cannbotdsl.range(0, width, VECTOR_SEG):
        pos = row * width + offset
        value = vdiv(vload(values, pos), denominator, mask=mask, precision_mode=True)
        value = vselect(zero, vmul(value, gain, mask=mask), cond_mask=is_zero)
        vstore_pack(
            payload,
            pos,
            cast_fp8(value),
            mask,
            pack_mode=PackMode.B32_TO_B8,
        )


@jit
def _encode_hif8_row(values, payload, offset, width, denom, gain):
    mask = full_mask()
    for segment in cannbotdsl.range(0, width, VECTOR_SEG):
        pos = offset + segment
        normalized = vdiv(vload(values, pos), denom, mask=mask, precision_mode=True)
        normalized = vmul(normalized, gain, mask=mask)
        h8 = cast_hif8(normalized)
        vstore_pack(
            payload,
            pos,
            vreinterpret(h8, dtypes.float8_e4m3fn),
            mask,
            pack_mode=PackMode.B32_TO_B8,
        )


class QRowQuant:
    def __init__(self):
        self.row = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((1, KVR_MAX)), depth=2
        )
        self.payload = RingBuffer(
            MemLoc.UB, dtypes.float8_e4m3fn, make_layout((1, KVR_MAX)), depth=2
        )
        self.scalar = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, 8)))

    @jit
    def process_rows(self, q_fp2d, q2d, descale_q2d, heads, kvr, start, stride, rows):
        row_tiler = make_tiler((1, kvr), alignment=(1, VECTOR_SEG))
        for r in cannbotdsl.range(start, rows, stride):
            token = r // heads
            head = r % heads
            mem_copy(
                self.row.next_write(), tile_slice(q_fp2d, row_tiler, (token, head))
            )
            values = self.row.next_read()
            payload = self.payload.next_write()
            with vf(mode="simd"):
                _encode_fp32_q_row(values, payload, self.scalar, 0, kvr)
                vmem_bar(mode="vst_vld")
            mem_copy(
                tile_slice(q2d, row_tiler, (token, head)),
                self.payload.next_read()[None, :kvr],
            )
            mem_copy(
                tile_slice(descale_q2d, (1, 1), (r, 0)),
                tile_slice(self.scalar, (1, 1), (0, 0)),
            )


class QAmaxStage:
    def __init__(self):
        self.row = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((1, KVR_MAX)), depth=2
        )
        self.scalar = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, 8)))

    @jit
    def partial_amax(self, q_fp2d, ws_amax, heads, kvr, block, blocks, rows):
        row_tiler = make_tiler((1, kvr), alignment=(1, VECTOR_SEG))
        ws_col = ws_amax.view((ws_amax.shape[0], 1))
        with vf(mode="simd"):
            vstore_first(self.scalar, 0, vdups(0.0, dtypes.float32, mask=full_mask()))
            vmem_bar(mode="vst_vld")
        for r in cannbotdsl.range(block, rows, blocks):
            token = r // heads
            head = r % heads
            mem_copy(
                self.row.next_write(), tile_slice(q_fp2d, row_tiler, (token, head))
            )
            row_read = self.row.next_read()
            with vf(mode="simd"):
                one = update_mask(1, elem_bits=32)[0]
                peak = _merge_amax(
                    vload_broadcast(self.scalar, 0),
                    _q_tile_amax(row_read, 0, kvr),
                    one,
                )
                vstore_first(self.scalar, 0, peak)
                vmem_bar(mode="vst_vld")
        # The next stage reads this slot only after the launch-wide barrier.
        mem_copy(
            tile_slice(ws_col, (1, 1), (block, 0)),
            tile_slice(self.scalar, (1, 1), (0, 0)),
        )


@jit
def _hif8_scale_from_partials(scalar, slots, ws_amax, blocks):
    ws_row = ws_amax.view((1, ws_amax.shape[0]))
    with vf(mode="simd"):
        init_mask = update_mask(1, elem_bits=32)[0]
        vstore_first(scalar, 2, vdups(0.0, dtypes.float32, mask=init_mask))
        vmem_bar(mode="vst_vld")
    for first_slot in cannbotdsl.range(0, blocks, AMAX_VECTOR_LANES):
        mem_copy(
            slots.next_write(),
            tile_slice(
                ws_row, (1, AMAX_VECTOR_LANES), (0, first_slot // AMAX_VECTOR_LANES)
            ),
        )
        slots_read = slots.next_read()
        with vf(mode="simd"):
            partial_mask = update_mask(1, elem_bits=32)[0]
            slot_mask = update_mask(
                min(blocks - first_slot, AMAX_VECTOR_LANES), elem_bits=32
            )[0]
            partial_max = _merge_amax(
                vload_broadcast(scalar, 2),
                vreduce_max(vload(slots_read, 0), mask=slot_mask),
                mask=partial_mask,
            )
            vstore_first(scalar, 2, partial_max)
            vmem_bar(mode="vst_vld")
    with vf(mode="simd"):
        one = update_mask(1, elem_bits=32)[0]
        amax = vload_broadcast(scalar, 2)
        limit = vdups(HIF8_MAX, dtypes.float32, mask=one)
        scale = vdiv(amax, limit, mask=one, precision_mode=True)
        # A normal peak can have a subnormal scale. Never divide by a scale
        # flushed to zero. In this range use (Q / peak) * 2**15 for encoding.
        boundary = vdups(HIF8_NORMAL_PEAK, dtypes.float32, mask=one)
        tiny = vlt(amax, boundary, mask=one)
        # At 2**-111 the FP32 spacing is 2**-134. Adding this bias rounds
        # peak * 2**134 to the exact mantissa of peak / 2**15 in units of
        # 2**-149. Store the bits directly, without another FP operation.
        biased = vadd(amax, boundary, mask=one)
        mantissa = vsub(
            vreinterpret(biased, dtypes.int32),
            vreinterpret(boundary, dtypes.int32),
            mask=one,
        )
        bits = vselect(mantissa, vreinterpret(scale, dtypes.int32), cond_mask=tiny)
        zero = vdups(0.0, dtypes.float32, mask=one)
        zero_mask = veq(amax, zero, mask=one)
        ones = vdups(1.0, dtypes.float32, mask=one)
        denom = vselect(amax, scale, cond_mask=tiny)
        denom = vselect(ones, denom, cond_mask=zero_mask)
        gain = vselect(limit, ones, cond_mask=tiny)
        gain = vselect(zero, gain, cond_mask=zero_mask)
        vstore_first(scalar, 0, vreinterpret(bits, dtypes.float32))
        vstore_first(scalar, 1, denom)
        vstore_first(scalar, 2, gain)
        vmem_bar(mode="vst_vld")


class QGlobalQuant:
    def __init__(self):
        self.row = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((1, KVR_MAX)), depth=2
        )
        self.slots = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((1, 64)), depth=1
        )
        self.payload = RingBuffer(
            MemLoc.UB, dtypes.uint8, make_layout((1, KVR_MAX)), depth=2
        )
        self.scalar = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, 8)))

    @jit
    def quantize_rows(
        self,
        q_fp2d,
        q2d,
        descale_q_gm,
        ws_amax,
        heads,
        kvr,
        blocks,
        start,
        stride,
        rows,
        write_descale,
    ):
        row_tiler = make_tiler((1, kvr), alignment=(1, VECTOR_SEG))
        descale_2d = descale_q_gm.view((1, 1))
        _hif8_scale_from_partials(self.scalar, self.slots, ws_amax, blocks)
        if write_descale:
            mem_copy(
                tile_slice(descale_2d, (1, 1), (0, 0)),
                tile_slice(self.scalar, (1, 1), (0, 0)),
            )
        for r in cannbotdsl.range(start, rows, stride):
            token = r // heads
            head = r % heads
            mem_copy(
                self.row.next_write(), tile_slice(q_fp2d, row_tiler, (token, head))
            )
            row_read = self.row.next_read()
            payload_write = self.payload.next_write()
            with vf(mode="simd"):
                denom_vec = vload_broadcast(self.scalar, 1)
                gain_vec = vload_broadcast(self.scalar, 2)
                _encode_hif8_row(row_read, payload_write, 0, kvr, denom_vec, gain_vec)
                vmem_bar(mode="vst_vld")
            payload_read = self.payload.next_read()
            if const_expr(isinstance(kvr, int)):
                byte_view = tile_slice(payload_read, (1, kvr), (0, 0))
            else:
                byte_view = from_tensor(
                    payload_read,
                    dtype=dtypes.uint8,
                    layout=make_layout((1, kvr)),
                    offset=0,
                )
            mem_copy(tile_slice(q2d, row_tiler, (token, head)), byte_view)


QB_WIDE_PANEL_MAX_ROWS = 8
QB_MEDIUM_PANEL_MAX_ROWS = 64
FRONT_ACTUAL_ROWS_MAX = 64


# One parameter order for the Host launcher, Kernel signature, and TensorSpecs.
@dataclass(frozen=True)
class _ArgumentField:
    name: str
    annotation: object
    modes: tuple = (0, 1, 2, 3)


_TENSOR_QUANT_MODES = (2, 3)
_ARGUMENT_FIELDS = (
    _ArgumentField("x", Tensor),
    _ArgumentField("wqa", Tensor),
    _ArgumentField("wqb", Tensor),
    _ArgumentField("wkva", Tensor),
    _ArgumentField("wkb", Tensor),
    _ArgumentField("norm_weight_qa", Tensor),
    _ArgumentField("norm_weight_kva", Tensor),
    _ArgumentField("kv_cache", Tensor),
    _ArgumentField("cache_index", Tensor),
    _ArgumentField("quant_scale_kv", Tensor, _TENSOR_QUANT_MODES),
    _ArgumentField("rope_sin", Tensor),
    _ArgumentField("rope_cos", Tensor),
    _ArgumentField("q", Tensor),
    _ArgumentField("descale_q", Tensor, _TENSOR_QUANT_MODES),
    _ArgumentField("qr", Tensor),
    _ArgumentField("ws_qa_raw", Tensor),
    _ArgumentField("ws_qa_fp32", Tensor),
    _ArgumentField("ws_kva_raw", Tensor),
    _ArgumentField("ws_kva_fp32", Tensor),
    _ArgumentField("ws_q_proj", Tensor),
    _ArgumentField("ws_qb_aux", Tensor),
    _ArgumentField("ws_q_fp", Tensor, _TENSOR_QUANT_MODES),
    _ArgumentField("ws_amax", Tensor, (3,)),
    _ArgumentField("norm_eps", dtypes.float32),
    _ArgumentField("qr_scale", dtypes.float32),
    _ArgumentField("kvr_scale", dtypes.float32),
    _ArgumentField("cache_mode", dtypes.int64),
    _ArgumentField("rope_mode", dtypes.int64),
    _ArgumentField("profile", dtypes.int64),
    _ArgumentField("window_rows", dtypes.int64),
    _ArgumentField("qa_width", dtypes.int64),
    _ArgumentField("kva_width", dtypes.int64),
    _ArgumentField("qa_single_n", dtypes.int64),
    _ArgumentField("kva_single_n", dtypes.int64),
    _ArgumentField("qb_columns", dtypes.int64),
    _ArgumentField("wkb_columns", dtypes.int64),
    _ArgumentField("fused_nope", dtypes.int64),
    _ArgumentField("qa_reuse_a", dtypes.int64),
    _ArgumentField("qb_reuse_a", dtypes.int64),
    _ArgumentField("qa_load_hint", dtypes.int32),
    _ArgumentField("qb_load_hint", dtypes.int32),
    _ArgumentField("wkb_load_hint", dtypes.int32),
    _ArgumentField("kr_address", dtypes.int64, (0, 1)),
    _ArgumentField("qa_address", dtypes.int64, (3,)),
)
_HOST_CORE_FIELD = _ArgumentField("core_num", dtypes.int64)
_KERNEL_FIELDS = tuple(
    tuple(field for field in _ARGUMENT_FIELDS if mode in field.modes)
    for mode in range(4)
)
_HOST_FIELDS = tuple(fields + (_HOST_CORE_FIELD,) for fields in _KERNEL_FIELDS)
_FP8_WIDTH_ARG = next(
    i for i, field in enumerate(_HOST_FIELDS[2]) if field.name == "fused_nope"
)
_HIF8_WIDTH_ARG = next(
    i for i, field in enumerate(_HOST_FIELDS[3]) if field.name == "fused_nope"
)


def _surface_signature(mode, *, host_surface=False):
    fields = (_HOST_FIELDS if host_surface else _KERNEL_FIELDS)[mode]
    if host_surface:
        fields = (_ArgumentField("kernel_config", cannbotdsl.Constexpr[tuple]), *fields)

    def decorate(function):
        parameters = [
            inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        parameters.extend(
            inspect.Parameter(
                field.name,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                annotation=field.annotation,
            )
            for field in fields
        )
        function.__signature__ = inspect.Signature(parameters)
        if host_surface:
            function.__annotations__ = {
                field.name: field.annotation for field in fields
            }
        return function

    return decorate


@dataclass(frozen=True)
class _WindowInputs:
    x: Tensor
    wqa: Tensor
    wqb: Tensor
    wkva: Tensor
    wkb: Tensor
    norm_weight_qa: Tensor
    norm_weight_kva: Tensor
    kv_cache: Tensor
    cache_index: Tensor
    rope_sin: Tensor
    rope_cos: Tensor
    scale_gm: Optional[Tensor]


@dataclass(frozen=True)
class _WindowWorkspace:
    q: Tensor
    qr: Tensor
    qa_raw: Tensor
    qa_fp32: Tensor
    kva_raw: Tensor
    kva_fp32: Tensor
    q_proj: Tensor
    qb_aux: Tensor
    descale: Optional[Tensor]
    q_fp: Optional[Tensor]
    amax: Optional[Tensor]
    first_window: object


@dataclass(frozen=True)
class _WindowOptions:
    norm_eps: object
    qr_scale: object
    kvr_scale: object
    cache_mode: object
    rope_mode: object
    profile: object
    window_rows: object
    qa_width: object
    kva_width: object
    qa_single_n: object
    kva_single_n: object
    qb_columns: object
    wkb_columns: object
    fused_nope: object
    qa_reuse_a: object
    qb_reuse_a: object
    qa_load_hint: object
    qb_load_hint: object
    wkb_load_hint: object
    nz: bool
    fp8: bool
    hif8: bool
    kr_address: object = 0
    qa_address: object = 0


@jit
def _finish_stage(reset_sync_id=True):
    # The grid barrier uses flags 13 through 15, above the QA/KVA handoff flags.
    global_sync_all(flag_ids=(13, 14, 15))
    # Keep the rewind adjacent to the grid barrier for the on-chip planner.
    onchip_rewind(reset_sync_id=reset_sync_id)
    # On 9201 the local handshakes retire on FIX/V. Order the next stage's
    # MTE2 reads of peer-written GM behind those handshakes on both cores.
    cube_sync_all()
    vec_sync_all()


@jit
def _finish_kva_and_qr(defer_cube_qr=False):
    # Flags 9 and 11 are paired AIC/AIV handoffs (mode 2); 10 and 12 rendezvous across groups (mode 0).
    kva_local, qr_grid, kva_grid = 9, 10, 12
    cube_sync_all()
    vec_sync_all()

    # Each producer publishes before waiting on the other result.
    cube_sync_block_arrive(PIPE.MTE3, kva_local, mode=2)
    vec_sync_block_arrive(PIPE.MTE3, qr_grid, mode=0)
    vec_sync_block_wait(PIPE.S, qr_grid, mode=0)
    vec_sync_block_arrive(PIPE.MTE3, COMPACT_QR_READY_FLAG, mode=2)
    if const_expr(not defer_cube_qr):
        cube_sync_block_wait(PIPE.S, COMPACT_QR_READY_FLAG, mode=2)

    # The KVA rendezvous is on Vector only. On 9201 the paired wait
    # retires on V, so drain it before publishing on MTE3.
    vec_sync_block_wait(PIPE.S, kva_local, mode=2)
    vec_sync_all()
    vec_sync_block_arrive(PIPE.MTE3, kva_grid, mode=0)
    vec_sync_block_wait(PIPE.S, kva_grid, mode=0)

    # Adjacent local drains let the planner release each core's Buffer IDs.
    # The two cores may pass this boundary at different times.
    cube_sync_all()
    vec_sync_all()
    onchip_rewind(reset_sync_id=False)


# All modes use BF16 CQ and WQB output; every Matmul accumulates in FP32 L0C.
@jit
def _quantize_hif8_q(q_fp, q, descale, partials, fused_nope):
    tokens, heads, kvr = q.shape
    rows = tokens * heads
    block = get_block_idx()
    blocks = get_block_num()
    q_fp2d = q_fp.view((tokens, heads * kvr))
    # The fused producer published its per-core peaks at the window barrier.
    if fused_nope == 0:
        QAmaxStage().partial_amax(q_fp2d, partials, heads, kvr, block, blocks, rows)
        _finish_stage()
    if block < rows:
        QGlobalQuant().quantize_rows(
            q_fp2d,
            q.view((tokens, heads * kvr)),
            descale,
            partials,
            heads,
            kvr,
            blocks,
            block,
            blocks,
            rows,
            block == 0,
        )


@jit
def _checkpoint_scale(partials, scale, descale):
    block = get_block_idx()
    blocks = get_block_num()
    if block == 0:
        scalar = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, SCALE_ROW_FLOATS)))
        slots = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((1, AMAX_VECTOR_LANES)), depth=1
        )
        with vf(mode="simd"):
            mask = update_mask(SCALE_ROW_FLOATS, elem_bits=32)[0]
            vstore(scalar, 0, vdups(0.0, dtypes.float32, mask=mask), mask)
            vmem_bar(mode="vst_vld")
        _hif8_scale_from_partials(scalar, slots, partials, blocks)
        mem_copy(descale.view((1, 1)), scalar[None, :1])
        mem_copy(scale, scalar)
    _finish_stage(reset_sync_id=False)


@dataclass(frozen=True)
class _WindowGrid:
    block: object
    blocks: object
    tokens: object
    rows: object
    tiles: object
    heads: object
    q_lora: object
    kvr: object
    nope: object
    head_dim: object
    rows_qb: object
    windowed: bool = False


@dataclass(frozen=True)
class _FrontWork:
    x: Tensor
    weight: Tensor
    raw: Tensor
    fp32: Tensor
    n: object
    single_n: object


@jit
def _rewind_branch_buffers(windowed, cube, reset_sync_id=True):
    # A runtime branch inside the window loop can be revisited. The allocator
    # needs local completion in the selected arm before reusing that core's IDs.
    if const_expr(windowed):
        if const_expr(cube):
            cube_sync_all()
        else:
            vec_sync_all()
    onchip_rewind(reset_sync_id=reset_sync_id)


@jit
def _front_tile_path(
    bm, width, work, grid, options, qa, split, large_panel, compact, paired, bf16
):
    _rewind_branch_buffers(grid.windowed, cube=True)
    panel = 512 if const_expr(large_panel) else NZ_PANEL_K
    direct_rows = options.nz and bm <= FRONT_ACTUAL_ROWS_MAX and bf16 and not split
    projection = NzProjection(
        bm,
        width,
        1,
        options.nz,
        qa and width == 128,
        panel_k=panel,
        use_actual_rows=direct_rows,
        reuse_a=paired,
        weight_l2_hint=options.qa_load_hint if const_expr(qa) else 0,
    )
    output = work.fp32 if const_expr(split) else work.raw
    dim = work.x.shape[1]
    parts = output.shape[0] // grid.rows if const_expr(split) else 1
    if const_expr(paired):
        projection.project_column_pair(
            work.x, work.weight, output, dim, work.n, grid.tiles, grid.block, parts
        )
    else:
        direct_panels = 0
        if const_expr(options.nz and bm <= CUBE_M_ALIGNMENT and bf16 and split):
            if const_expr(qa and projection.panel_k == NZ_PANEL_K):
                alignment = QA_DIRECT_PARTS * NZ_PANEL_K
                if dim % alignment == 0:
                    direct_panels = dim // alignment
            elif const_expr(not qa):
                direct_panels = KVA_GROUP_PANELS
        projection.project_front_groups(
            work.x,
            work.weight,
            output,
            dim,
            work.n,
            grid.tiles,
            grid.block,
            grid.blocks,
            parts,
            work.single_n,
            split,
            direct_panels=direct_panels,
            compact_tail=compact,
        )


@jit
def _front_width_path(
    bm, width, work, grid, options, qa, split, large_panel, compact, bf16
):
    if const_expr(
        qa
        and split
        and options.nz
        and bf16
        and bm == PREFILL_ROWS
        and width in (96, 128)
    ):
        if options.qa_reuse_a != 0:
            _front_tile_path(
                bm,
                width,
                work,
                grid,
                options,
                qa,
                split,
                large_panel,
                compact,
                True,
                bf16,
            )
        else:
            _front_tile_path(
                bm,
                width,
                work,
                grid,
                options,
                qa,
                split,
                large_panel,
                compact,
                False,
                bf16,
            )
    else:
        _front_tile_path(
            bm, width, work, grid, options, qa, split, large_panel, compact, False, bf16
        )


@jit
def _front_width(bm, width, work, grid, options, qa, split, large_panel, compact, bf16):
    allow_96 = not qa or not options.nz or grid.q_lora == 1536
    allow_80 = qa and (not options.nz or grid.q_lora == 640)
    if width == 128:
        _front_width_path(
            bm, 128, work, grid, options, qa, split, large_panel, compact, bf16
        )
    elif const_expr(allow_96) and width == 96:
        _front_width_path(
            bm, 96, work, grid, options, qa, split, large_panel, compact, bf16
        )
    elif const_expr(allow_80) and width == 80:
        _front_width_path(
            bm, 80, work, grid, options, qa, split, large_panel, compact, bf16
        )
    elif width == 64:
        _front_width_path(
            bm, 64, work, grid, options, qa, split, large_panel, compact, bf16
        )
    else:
        _front_width_path(
            bm, 16, work, grid, options, qa, split, large_panel, compact, bf16
        )


@jit
def _project_front(bm, width, work, grid, options, qa, compact, bf16, both_unsplit):
    if work.fp32.shape[0] != 0:
        _front_width(bm, width, work, grid, options, qa, True, False, compact, bf16)
    elif const_expr(options.nz and bm <= 8):
        if both_unsplit and work.x.shape[1] % 512 == 0:
            _front_width(bm, width, work, grid, options, qa, False, True, compact, bf16)
        else:
            _front_width(
                bm, width, work, grid, options, qa, False, False, compact, bf16
            )
    else:
        _front_width(bm, width, work, grid, options, qa, False, False, compact, bf16)


@jit
def _normalize_qa(bm, raw, qb_input, inputs, options, grid, split, pad_tail):
    parts = raw.shape[0] // grid.rows if const_expr(split) else 1
    if const_expr(
        split
        and bm == PREFILL_ROWS
        and (
            options.fp8
            or (
                options.nz
                and not options.hif8
                and (
                    grid.q_lora == Q_LORA_MAX
                    or inputs.kv_cache.dtype == dtypes.float8_e4m3fn
                )
            )
        )
    ):
        if parts * grid.q_lora * ITEM_F32 > FRONT_PARTIAL_BYTES:
            _normalize_qa_rows(
                bm, raw, qb_input, inputs, options, grid, split, parts, pad_tail, True
            )
        else:
            _normalize_qa_rows(
                bm, raw, qb_input, inputs, options, grid, split, parts, pad_tail
            )
    elif const_expr(options.nz and split and 8 < bm <= 64 and grid.q_lora == 1536):
        if raw.shape[0] == 4 * bm:
            onchip_rewind(reset_sync_id=True)
            if grid.block < grid.tokens:
                normalize_four_qa_parts(
                    raw,
                    inputs.norm_weight_qa,
                    qb_input,
                    grid.tokens,
                    grid.rows,
                    options.norm_eps,
                    options.qr_scale,
                    grid.block,
                    grid.blocks,
                )
            if pad_tail:
                QaRmsNorm().zero_tail(
                    qb_input, grid.q_lora, grid.tokens + grid.block, grid.blocks
                )
        else:
            _normalize_qa_rows(
                bm, raw, qb_input, inputs, options, grid, split, parts, pad_tail
            )
    else:
        _normalize_qa_rows(
            bm, raw, qb_input, inputs, options, grid, split, parts, pad_tail
        )


@jit
def _normalize_qa_rows(
    bm, raw, qb_input, inputs, options, grid, split, parts, pad_tail, wide=False
):
    _rewind_branch_buffers(grid.windowed, cube=False)
    qa_norm = QaRmsNorm(split, parts, wide)
    if grid.block < grid.tokens:
        qa_norm.process_rows_bf16(
            raw,
            inputs.norm_weight_qa,
            qb_input,
            grid.q_lora,
            options.norm_eps,
            options.qr_scale,
            grid.block,
            grid.blocks,
            grid.tokens,
            replay_x=inputs.x
            if const_expr(options.nz and options.hif8 and bm <= 8)
            else None,
            qa_address=options.qa_address,
        )
    if const_expr(bm != PREFILL_ROWS):
        if pad_tail:
            qa_norm.zero_tail(
                qb_input, grid.q_lora, grid.tokens + grid.block, grid.blocks
            )


@jit
def _process_kv(raw, inputs, options, grid, split, rope_active, rewind=True):
    parts = raw.shape[0] // grid.rows if const_expr(split) else 1
    if rope_active:
        if const_expr(rewind):
            _rewind_branch_buffers(grid.windowed, cube=False)
        chain = KvChain(True, split, parts)
        if grid.block < grid.tokens:
            chain.process_rows_rope(
                raw,
                inputs.norm_weight_kva,
                inputs.kv_cache,
                inputs.cache_index,
                inputs.rope_sin,
                inputs.rope_cos,
                options.rope_mode,
                inputs.scale_gm,
                grid.kvr,
                options.norm_eps,
                options.kvr_scale,
                grid.block,
                grid.blocks,
                grid.tokens,
                options.cache_mode,
                inputs.x,
                options.kr_address if const_expr(options.nz) else inputs.wkva,
                options.nz,
            )
    else:
        if const_expr(rewind):
            _rewind_branch_buffers(grid.windowed, cube=False)
        chain = KvChain(False, split, parts)
        if grid.block < grid.tokens:
            chain.process_rows(
                raw,
                inputs.norm_weight_kva,
                inputs.kv_cache,
                inputs.cache_index,
                inputs.scale_gm,
                grid.kvr,
                options.norm_eps,
                options.kvr_scale,
                grid.block,
                grid.blocks,
                grid.tokens,
                options.cache_mode,
                inputs.x,
                options.kr_address if const_expr(options.nz) else inputs.wkva,
                options.nz,
            )


@jit
def _process_head(
    bm, nope, qb_input, wkb2d, inputs, ws, options, grid, rotate, compact, m80, windowed
):
    if const_expr(options.hif8 and windowed):
        if ws.q_fp.shape[0] == 0:
            _run_head_projection(
                bm,
                nope,
                qb_input,
                wkb2d,
                inputs,
                ws,
                options,
                grid,
                rotate,
                compact,
                m80,
                True,
            )
        else:
            _run_head_projection(
                bm,
                nope,
                qb_input,
                wkb2d,
                inputs,
                ws,
                options,
                grid,
                rotate,
                compact,
                m80,
                False,
            )
    else:
        _run_head_projection(
            bm,
            nope,
            qb_input,
            wkb2d,
            inputs,
            ws,
            options,
            grid,
            rotate,
            compact,
            m80,
            False,
        )


@jit
def _run_head_projection(
    bm,
    nope,
    qb_input,
    wkb2d,
    inputs,
    ws,
    options,
    grid,
    rotate,
    compact,
    m80,
    checkpoint,
):
    if const_expr(rotate or options.fp8 or options.hif8):
        # Reuse the Vector buffers only after their Cache stores drain.
        vec_sync_all()
    # HiF8 head variants need distinct counters through their generated FIXPIPE drains.
    _rewind_branch_buffers(grid.windowed, cube=True, reset_sync_id=not options.hif8)
    head_dst = ws.q_fp if const_expr(options.hif8 and not checkpoint) else ws.q
    q2d = head_dst.view((grid.tokens, grid.heads * grid.kvr))
    scales = (
        ws.descale.view((grid.tokens, grid.heads)) if const_expr(options.fp8) else None
    )
    qb_checkpoint = None
    if const_expr(checkpoint):
        qb_checkpoint = ws.q_proj
    projection = HeadProjection(
        bm,
        nope,
        rotate,
        options.fp8,
        options.hif8,
        bf16_mode=inputs.kv_cache.dtype == dtypes.bfloat16,
        q_lora=grid.q_lora if const_expr(options.nz) else 0,
        compact_tail=compact,
        compact_b0=m80,
        checkpoint=checkpoint,
    )
    projection.run(
        qb_input,
        inputs.wqb,
        wkb2d,
        q2d,
        scales,
        inputs.rope_sin,
        inputs.rope_cos,
        options.rope_mode,
        grid.heads,
        grid.block,
        grid.blocks,
        qb_checkpoint=qb_checkpoint,
        partials=ws.amax,
        first_window=ws.first_window,
        windowed=grid.windowed,
    )


@jit
def _process_head_width(
    bm, nope, qb_input, wkb2d, inputs, ws, options, grid, windowed, m80
):
    if const_expr(nope != 256):
        if inputs.rope_sin.shape[0] != 0:
            _process_head(
                bm,
                nope,
                qb_input,
                wkb2d,
                inputs,
                ws,
                options,
                grid,
                True,
                False,
                False,
                windowed,
            )
        else:
            _process_head_no_rope(
                bm, nope, qb_input, wkb2d, inputs, ws, options, grid, windowed, m80
            )
    else:
        _process_head(
            bm,
            nope,
            qb_input,
            wkb2d,
            inputs,
            ws,
            options,
            grid,
            False,
            False,
            False,
            windowed,
        )


@jit
def _process_head_no_rope(
    bm, nope, qb_input, wkb2d, inputs, ws, options, grid, windowed, m80
):
    if const_expr(
        options.nz
        and bm == PREFILL_ROWS
        and nope == 128
        and not windowed
        and inputs.kv_cache.dtype == dtypes.bfloat16
    ):
        if ws.qr.shape[0] == 0:
            if m80:
                _process_head(
                    bm,
                    nope,
                    qb_input,
                    wkb2d,
                    inputs,
                    ws,
                    options,
                    grid,
                    False,
                    True,
                    True,
                    windowed,
                )
            else:
                _process_head(
                    bm,
                    nope,
                    qb_input,
                    wkb2d,
                    inputs,
                    ws,
                    options,
                    grid,
                    False,
                    True,
                    False,
                    windowed,
                )
        else:
            _process_head(
                bm,
                nope,
                qb_input,
                wkb2d,
                inputs,
                ws,
                options,
                grid,
                False,
                False,
                False,
                windowed,
            )
    else:
        _process_head(
            bm,
            nope,
            qb_input,
            wkb2d,
            inputs,
            ws,
            options,
            grid,
            False,
            False,
            False,
            windowed,
        )


@jit
def _project_qb_tiles(bm, width, qb_input, inputs, ws, options, grid, bf16, reuse):
    _rewind_branch_buffers(grid.windowed, cube=True)
    panel = (
        (512 if width <= 192 else NZ_PANEL_K)
        if bm <= QB_WIDE_PANEL_MAX_ROWS and grid.q_lora != 640
        else NZ_PANEL_K
        if bm <= QB_MEDIUM_PANEL_MAX_ROWS and grid.q_lora != 640 and bf16
        else CUBE_BK
    )
    qb = NzProjection(
        bm, width, 1, panel_k=panel, reuse_a=reuse, weight_l2_hint=options.qb_load_hint
    )
    if const_expr(reuse):
        qb.project_column_pair(
            qb_input,
            inputs.wqb,
            ws.q_proj,
            grid.q_lora,
            grid.rows_qb,
            grid.tiles,
            grid.block,
        )
    else:
        qb.project_owner(
            qb_input,
            inputs.wqb,
            ws.q_proj,
            grid.q_lora,
            grid.rows_qb,
            grid.tiles,
            grid.block,
            grid.blocks,
            grid.tokens,
        )


@jit
def _project_qb_columns(bm, qb_input, inputs, ws, options, grid, bf16):
    width = options.qb_columns
    if width == 96:
        if const_expr(bm == PREFILL_ROWS and bf16):
            if options.qb_reuse_a != 0:
                _project_qb_tiles(
                    bm, 96, qb_input, inputs, ws, options, grid, bf16, True
                )
            else:
                _project_qb_tiles(
                    bm, 96, qb_input, inputs, ws, options, grid, bf16, False
                )
        else:
            _project_qb_tiles(bm, 96, qb_input, inputs, ws, options, grid, bf16, False)
    elif width == 128:
        _project_qb_tiles(bm, 128, qb_input, inputs, ws, options, grid, bf16, False)
    elif const_expr(bf16) and width == 192:
        _project_qb_tiles(bm, 192, qb_input, inputs, ws, options, grid, bf16, False)
    elif const_expr(bf16) and width == 256:
        _project_qb_tiles(bm, 256, qb_input, inputs, ws, options, grid, bf16, False)
    else:
        _project_qb_tiles(bm, 64, qb_input, inputs, ws, options, grid, bf16, False)


@jit
def _project_qb(bm, qb_input, inputs, ws, options, grid, bf16):
    if const_expr(options.nz):
        if const_expr(bm <= 16 and grid.q_lora in (1536, 2048) and bf16):
            if grid.heads >= 96 and grid.head_dim == 192:
                onchip_rewind(reset_sync_id=True)
                QbFourHeads(bm, 192, grid.q_lora).project_owner(
                    qb_input,
                    inputs.wqb,
                    ws.q_proj,
                    grid.rows_qb,
                    grid.tiles,
                    grid.block,
                    grid.blocks,
                )
            elif grid.heads >= 96 and grid.head_dim == 256:
                onchip_rewind(reset_sync_id=True)
                QbFourHeads(bm, 256, grid.q_lora).project_owner(
                    qb_input,
                    inputs.wqb,
                    ws.q_proj,
                    grid.rows_qb,
                    grid.tiles,
                    grid.block,
                    grid.blocks,
                )
            else:
                _project_qb_columns(bm, qb_input, inputs, ws, options, grid, bf16)
        else:
            _project_qb_columns(bm, qb_input, inputs, ws, options, grid, bf16)
    else:
        if const_expr(grid.windowed):
            _rewind_branch_buffers(True, cube=True)
        NdProjection(bm, 1).project_owner(
            qb_input,
            inputs.wqb,
            ws.q_proj,
            grid.q_lora,
            grid.rows_qb,
            grid.tiles,
            grid.block,
            grid.blocks,
            grid.tokens,
        )


@jit
def _project_wkb_window(bm, q2d, wkb2d, ws, options, grid):
    grouped = options.nz and not options.fp8
    if const_expr(bm == PREFILL_ROWS):
        if options.wkb_columns == 256:
            _rewind_branch_buffers(grid.windowed, cube=True)
            project_wkb(
                bm,
                grouped,
                ws.q_proj,
                wkb2d,
                q2d,
                grid.heads,
                grid.nope,
                grid.head_dim,
                grid.kvr,
                grid.tiles,
                grid.block,
                grid.blocks,
                grid.tokens,
                column_width=256,
                weight_l2_hint=options.wkb_load_hint,
            )
        else:
            _rewind_branch_buffers(grid.windowed, cube=True)
            project_wkb(
                bm,
                grouped,
                ws.q_proj,
                wkb2d,
                q2d,
                grid.heads,
                grid.nope,
                grid.head_dim,
                grid.kvr,
                grid.tiles,
                grid.block,
                grid.blocks,
                grid.tokens,
                weight_l2_hint=options.wkb_load_hint,
            )
    else:
        project_wkb(
            bm,
            grouped,
            ws.q_proj,
            wkb2d,
            q2d,
            grid.heads,
            grid.nope,
            grid.head_dim,
            grid.kvr,
            grid.tiles,
            grid.block,
            grid.blocks,
            grid.tokens,
            weight_l2_hint=options.wkb_load_hint,
        )


@jit
def _copy_bf16_tail(bm, q2d, inputs, ws, options, grid, head_batch, bf16):
    _rewind_branch_buffers(grid.windowed, cube=False)
    tail_copy = QTailCopy(
        True,
        ws.q_proj.dtype,
        head_batch=head_batch,
        batch_capable=bm >= ROPE_BATCH_MIN_TILE_ROWS or (bm >= 8 and bf16),
    )
    if grid.block < grid.tokens * grid.heads:
        if inputs.rope_sin.shape[0] != 0:
            tail_copy.process_rows_rope(
                ws.q_proj,
                q2d,
                inputs.rope_sin,
                inputs.rope_cos,
                options.rope_mode,
                grid.heads,
                grid.nope,
                grid.head_dim,
                grid.kvr,
                grid.block,
                grid.blocks,
                grid.tokens,
            )
        else:
            tail_copy.process_rows(
                ws.q_proj,
                q2d,
                grid.heads,
                grid.nope,
                grid.head_dim,
                grid.kvr,
                grid.block,
                grid.blocks,
                grid.tokens,
            )


@jit
def _project_staged_q(bm, qb_input, wkb2d, inputs, ws, options, grid, bf16):
    _project_qb(bm, qb_input, inputs, ws, options, grid, bf16)
    _finish_stage()
    q2d = ws.q.view((grid.tokens, grid.heads * grid.kvr))
    if const_expr(options.fp8 or options.hif8):
        fp2d = ws.q_fp.view((ws.q_fp.shape[0], grid.heads * grid.kvr))
        stage = QFpTailCopy(True)
        tail_items = (
            grid.tokens * grid.heads
            if grid.tokens < grid.blocks
            and grid.tokens * grid.heads <= (grid.heads - 1) * grid.blocks
            else grid.tokens
        )
        if grid.kvr != KV_LORA and grid.block < tail_items:
            if inputs.rope_sin.shape[0] != 0:
                stage.process_rows_rope(
                    ws.q_proj,
                    fp2d,
                    inputs.rope_sin,
                    inputs.rope_cos,
                    options.rope_mode,
                    grid.heads,
                    grid.nope,
                    grid.head_dim,
                    grid.kvr,
                    grid.block,
                    grid.blocks,
                    grid.tokens,
                )
            else:
                stage.process_rows(
                    ws.q_proj,
                    fp2d,
                    grid.heads,
                    grid.nope,
                    grid.head_dim,
                    grid.kvr,
                    grid.block,
                    grid.blocks,
                    grid.tokens,
                )
        _project_wkb_window(bm, fp2d, wkb2d, ws, options, grid)
        if const_expr(options.fp8):
            _finish_stage()
            descale2d = ws.descale.view((grid.tokens * grid.heads, 1))
            if grid.block < grid.tokens * grid.heads:
                QRowQuant().process_rows(
                    fp2d,
                    q2d,
                    descale2d,
                    grid.heads,
                    grid.kvr,
                    grid.block,
                    grid.blocks,
                    grid.tokens * grid.heads,
                )
    else:
        if grid.kvr != KV_LORA:
            if const_expr(options.nz and 8 <= bm <= 64):
                if grid.heads % 8 == 0:
                    _copy_bf16_tail(bm, q2d, inputs, ws, options, grid, 8, bf16)
                else:
                    _copy_bf16_tail(
                        bm, q2d, inputs, ws, options, grid, ROPE_HEAD_BATCH, bf16
                    )
            else:
                _copy_bf16_tail(
                    bm, q2d, inputs, ws, options, grid, ROPE_HEAD_BATCH, bf16
                )
        _project_wkb_window(bm, q2d, wkb2d, ws, options, grid)


@jit
def _finish_m80_head(inputs, ws, options, grid, paired_kva, preload_wqb):
    if const_expr(paired_kva):
        _finish_kva_and_qr(defer_cube_qr=preload_wqb)
    else:
        _finish_stage()
    if const_expr(paired_kva) or ws.kva_fp32.shape[0] != 0:
        _process_kv(ws.kva_fp32, inputs, options, grid, True, False, rewind=False)
    else:
        _process_kv(ws.kva_raw, inputs, options, grid, False, False, rewind=False)

    wkb2d = inputs.wkb.view((grid.heads * 128, KV_LORA))
    q2d = ws.q.view((grid.tokens, grid.heads * grid.kvr))
    head = HeadProjection(
        PREFILL_ROWS,
        128,
        False,
        False,
        False,
        bf16_mode=True,
        q_lora=grid.q_lora,
        compact_tail=True,
        compact_b0=True,
    )
    head.run(
        ws.qb_aux,
        inputs.wqb,
        wkb2d,
        q2d,
        None,
        inputs.rope_sin,
        inputs.rope_cos,
        options.rope_mode,
        grid.heads,
        grid.block,
        grid.blocks,
        preload_wqb_before_qr=preload_wqb,
    )


@jit
def _run_paired_m80(inputs, ws, options):
    # The host selects this route only for split NZ QA, BF16, NoPE128, no QR/RoPE.
    tokens, dim = inputs.x.shape
    heads = inputs.wkb.shape[0]
    q_lora = inputs.wqa.shape[1]
    kvr = inputs.wkva.shape[1]
    grid = _WindowGrid(
        get_block_idx(),
        get_block_num(),
        tokens,
        PREFILL_ROWS,
        1,
        heads,
        q_lora,
        kvr,
        128,
        128 + kvr - KV_LORA,
        inputs.wqb.shape[1],
    )
    qa_parts = ws.qa_fp32.shape[0] // PREFILL_ROWS
    onchip_rewind(reset_sync_id=True)
    qa = NzProjection(COMPACT_HEAD_ROWS, CUBE_BN, 1, panel_k=CUBE_BK, reuse_a=True)
    qa.project_column_pair(
        inputs.x,
        inputs.wqa,
        ws.qa_fp32,
        dim,
        q_lora,
        1,
        grid.block,
        qa_parts,
        out_m_stride=PREFILL_ROWS,
    )
    _finish_stage()

    paired_kva = (
        dim == 7168
        and kvr == KV_LORA + ROPE_DIM_MAX
        and options.kva_width == BKW
        and ws.kva_fp32.shape[0] == KVA_PAIR_PARTS * PREFILL_ROWS
    )
    if paired_kva:
        kva = NzProjection(COMPACT_HEAD_ROWS, BKW, 1, panel_k=CUBE_BK, reuse_a=True)
        kva.project_kva_pairs(
            inputs.x, inputs.wkva, ws.kva_fp32, dim, kvr, grid.block, PREFILL_ROWS
        )
    else:
        work = _FrontWork(
            inputs.x, inputs.wkva, ws.kva_raw, ws.kva_fp32, kvr, options.kva_single_n
        )
        _project_front(
            PREFILL_ROWS,
            options.kva_width,
            work,
            grid,
            options,
            False,
            True,
            True,
            False,
        )

    norm = QaRmsNorm(True, qa_parts)
    if grid.block < tokens:
        norm.process_rows_bf16(
            ws.qa_fp32,
            inputs.norm_weight_qa,
            ws.qb_aux,
            q_lora,
            options.norm_eps,
            options.qr_scale,
            grid.block,
            grid.blocks,
            tokens,
            fuse_split_rms=q_lora == 1536,
        )
    if paired_kva:
        if heads == 96:
            _finish_m80_head(inputs, ws, options, grid, True, True)
        else:
            _finish_m80_head(inputs, ws, options, grid, True, False)
    else:
        _finish_m80_head(inputs, ws, options, grid, False, False)


@jit
def _run_window(bm, inputs, ws, options, windowed=False, m80=False):
    nz_axis = 1 if const_expr(options.nz) else 0
    rows = ws.qb_aux.shape[0]
    q_lora, kvr = inputs.wqa.shape[nz_axis], inputs.wkva.shape[nz_axis]
    heads, nope, _ = inputs.wkb.shape
    grid = _WindowGrid(
        get_block_idx(),
        get_block_num(),
        inputs.x.shape[0],
        rows,
        rows // bm,
        heads,
        q_lora,
        kvr,
        nope,
        nope + kvr - KV_LORA,
        inputs.wqb.shape[nz_axis],
        windowed,
    )
    bf16 = inputs.kv_cache.dtype == dtypes.bfloat16
    rope_active = inputs.rope_sin.shape[0] != 0
    return_qr = ws.qr.shape[0] != 0
    compact_front = (
        options.fused_nope == 128 and not rope_active and not return_qr
        if const_expr(options.nz and bm == PREFILL_ROWS and not windowed and bf16)
        else False
    )
    both_unsplit = ws.qa_fp32.shape[0] == 0 and ws.kva_fp32.shape[0] == 0
    qa = _FrontWork(
        inputs.x, inputs.wqa, ws.qa_raw, ws.qa_fp32, q_lora, options.qa_single_n
    )
    kva = _FrontWork(
        inputs.x, inputs.wkva, ws.kva_raw, ws.kva_fp32, kvr, options.kva_single_n
    )
    _project_front(
        bm, options.qa_width, qa, grid, options, True, compact_front, bf16, both_unsplit
    )
    _finish_stage()
    _project_front(
        bm,
        options.kva_width,
        kva,
        grid,
        options,
        False,
        compact_front,
        bf16,
        both_unsplit,
    )

    qr_slot = 0
    if return_qr:
        qr_slot = 1
    qb_input = [ws.qb_aux, ws.qr][qr_slot]
    pad_tail = not return_qr and options.fused_nope == 0
    if ws.qa_fp32.shape[0] != 0:
        _normalize_qa(bm, ws.qa_fp32, qb_input, inputs, options, grid, True, pad_tail)
    else:
        _normalize_qa(bm, ws.qa_raw, qb_input, inputs, options, grid, False, pad_tail)
    wkb2d = inputs.wkb.view((heads * nope, KV_LORA))
    _finish_stage()
    if ws.kva_fp32.shape[0] != 0:
        _process_kv(ws.kva_fp32, inputs, options, grid, True, rope_active)
    else:
        _process_kv(ws.kva_raw, inputs, options, grid, False, rope_active)

    if const_expr(options.fp8 or (options.hif8 and windowed)):
        # Trace only the selected projection. The fused and staged FP8
        # paths use different workspaces and different grid barriers.
        if const_expr(options.fused_nope != 0):
            _process_head_width(
                bm,
                options.fused_nope,
                qb_input,
                wkb2d,
                inputs,
                ws,
                options,
                grid,
                windowed,
                False,
            )
        else:
            _project_staged_q(bm, qb_input, wkb2d, inputs, ws, options, grid, bf16)
    elif options.fused_nope != 0:
        if const_expr(_head_fits(bm, 128)) and options.fused_nope == 128:
            _process_head_width(
                bm, 128, qb_input, wkb2d, inputs, ws, options, grid, windowed, m80
            )
        elif const_expr(_head_fits(bm, 192)) and options.fused_nope == 192:
            _process_head_width(
                bm, 192, qb_input, wkb2d, inputs, ws, options, grid, windowed, False
            )
        elif const_expr(_head_fits(bm, 256)) and options.fused_nope == 256:
            _process_head_width(
                bm, 256, qb_input, wkb2d, inputs, ws, options, grid, windowed, False
            )
    else:
        _project_staged_q(bm, qb_input, wkb2d, inputs, ws, options, grid, bf16)
    if const_expr(options.hif8 and not windowed):
        _finish_stage()
        _quantize_hif8_q(ws.q_fp, ws.q, ws.descale, ws.amax, options.fused_nope)


@jit
def _token_slice(tensor, start, end):
    # Disabled optional arguments have zero rows, including in later windows.
    stop = min(tensor.shape[0], end)
    begin = min(start, stop)
    return tensor[begin:stop, None]


@jit
def _checkpoint_partials_end():
    blocks = get_block_num()
    return (blocks + AMAX_VECTOR_LANES - 1) // AMAX_VECTOR_LANES * AMAX_VECTOR_LANES


@jit
def _replay_checkpoint_width(nope, saved, wkb2d, q, sin, cos, scale, options, rotate):
    onchip_rewind(reset_sync_id=False)
    tokens, heads, kvr = q.shape
    projection = HeadProjection(PREFILL_ROWS, nope, rotate, False, True, replay=True)
    projection.replay_checkpoint(
        saved,
        wkb2d,
        q.view((tokens, heads * kvr)),
        sin,
        cos,
        scale,
        options.rope_mode,
        heads,
        get_block_idx(),
        get_block_num(),
        options.window_rows,
    )


@jit
def _replay_checkpoint_rope(nope, saved, wkb2d, q, sin, cos, scale, options):
    if const_expr(nope != 256):
        if sin.shape[0] != 0:
            _replay_checkpoint_width(
                nope, saved, wkb2d, q, sin, cos, scale, options, True
            )
        else:
            _replay_checkpoint_width(
                nope, saved, wkb2d, q, sin, cos, scale, options, False
            )
    else:
        _replay_checkpoint_width(nope, saved, wkb2d, q, sin, cos, scale, options, False)


@jit
def _replay_hif8_checkpoint(inputs, ws, options):
    heads = ws.q.shape[1]
    partials_end = _checkpoint_partials_end()
    # One aligned block after the per-core peaks publishes the global scale.
    scale = ws.amax[partials_end : partials_end + SCALE_ROW_FLOATS,].view(
        (1, SCALE_ROW_FLOATS)
    )
    _checkpoint_scale(ws.amax[:partials_end,], scale, ws.descale)

    wkb2d = inputs.wkb.view((heads * inputs.wkb.shape[1], KV_LORA))
    if const_expr(options.fused_nope != 0):
        _replay_checkpoint_rope(
            options.fused_nope,
            ws.q_proj,
            wkb2d,
            ws.q,
            inputs.rope_sin,
            inputs.rope_cos,
            scale,
            options,
        )
    cube_sync_all()
    vec_sync_all()


@jit
def _run_windows(inputs, ws, options):
    checkpoint = False
    if const_expr(options.hif8):
        if const_expr(options.fused_nope != 0):
            checkpoint = ws.q_fp.shape[0] == 0
    for start in cannbotdsl.range(0, inputs.x.shape[0], options.window_rows):
        # Order the next window's MTE2 reads after the previous grid handoff.
        # Keep these local effects off the completed loop backedge.
        if start != 0:
            cube_sync_all()
            vec_sync_all()
        end = min(start + options.window_rows, inputs.x.shape[0])
        window_inputs = _WindowInputs(
            inputs.x[start:end, None],
            inputs.wqa,
            inputs.wqb,
            inputs.wkva,
            inputs.wkb,
            inputs.norm_weight_qa,
            inputs.norm_weight_kva,
            inputs.kv_cache,
            inputs.cache_index[start:end,],
            _token_slice(inputs.rope_sin, start, end),
            _token_slice(inputs.rope_cos, start, end),
            inputs.scale_gm,
        )
        descale = ws.descale
        q_fp = ws.q_fp
        q_proj = ws.q_proj
        if const_expr(options.fp8):
            descale = ws.descale[start:end, None, None]
            q_fp = ws.q_fp[: min(end - start, ws.q_fp.shape[0]), None, None]
        elif const_expr(options.hif8):
            # Checkpoint mode has zero FP32 rows and stores QB at global token offsets.
            fp_rows = ws.q_fp.shape[0]
            q_fp = ws.q_fp[min(start, fp_rows) : min(end, fp_rows), None, None]
            qb_start = start if checkpoint else 0
            qb_end = end if checkpoint else ws.q_proj.shape[0]
            q_proj = ws.q_proj[qb_start:qb_end, None]
        window_ws = _WindowWorkspace(
            ws.q[start:end, None, None],
            _token_slice(ws.qr, start, end),
            ws.qa_raw,
            ws.qa_fp32,
            ws.kva_raw,
            ws.kva_fp32,
            q_proj,
            ws.qb_aux,
            descale,
            q_fp,
            ws.amax,
            start == 0,
        )
        _run_window(PREFILL_ROWS, window_inputs, window_ws, options, windowed=True)
        global_sync_all(flag_ids=(13, 14, 15))
        # The HiF8 replay is in the same device entry as the first-pass head.
        onchip_rewind(reset_sync_id=not options.hif8)
    cube_sync_all()
    vec_sync_all()
    if const_expr(options.hif8):
        onchip_rewind(reset_sync_id=False)
        if checkpoint:
            _replay_hif8_checkpoint(inputs, ws, options)
        else:
            _quantize_hif8_q(ws.q_fp, ws.q, ws.descale, ws.amax, options.fused_nope)


@jit
def _run_phases(inputs, ws, options, profile):
    ctrl = get_ctrl()
    if is_aiv():
        set_ctrl(ctrl & ~GLOBAL_SATURATION_CTRL)
    if const_expr(profile == GENERIC_PROFILE):
        _run_windows(inputs, ws, options)
    elif const_expr(profile == COMPACT_HEAD_ROWS):
        if const_expr(
            options.nz
            and inputs.kv_cache.dtype == dtypes.bfloat16
            and inputs.wqa.shape[1] == 1536
        ):
            if options.qa_reuse_a != 0:
                _run_paired_m80(inputs, ws, options)
            else:
                _run_window(PREFILL_ROWS, inputs, ws, options, m80=True)
        else:
            _run_window(PREFILL_ROWS, inputs, ws, options, m80=True)
    else:
        _run_window(profile, inputs, ws, options)
    if is_aiv():
        vec_sync_pipe(PIPE.V)
        set_ctrl(ctrl)


@kernel(
    profile=ProfileSpec(
        name="mla_prolog_v4",
        op_type="mla_prolog_v4",
        inputs=(
            "x",
            "wqa",
            "wqb",
            "wkva",
            "wkb",
            "norm_weight_qa",
            "norm_weight_kva",
            "cache_index",
        ),
        outputs=("q",),
        inouts=("kv_cache",),
    )
)
class MlaPrologKernel:
    def __init__(self, nz, profile, fused_nope=-1):
        self.nz = nz
        self.profile = profile
        self.fused_nope = fused_nope

    @_surface_signature(0)
    def run(self, *args):
        # Modes 0/1 share the ABI: 11 inputs, then Q, QR and six workspaces. Scalars start at 19.
        _run_phases(
            _WindowInputs(*args[:9], *args[9:11], None),
            _WindowWorkspace(args[11], *args[12:19], None, None, None, True),
            _WindowOptions(*args[19:-1], self.nz, False, False, args[-1]),
            self.profile,
        )

    @_surface_signature(2)
    def run_fp8(self, *args):
        # Mode 2 inserts quant_scale_kv at 9, descale_q at 13 and the FP32 Q workspace at 21.
        # Keep the runtime width slot in the ABI and specialize on the compile key.
        options = _WindowOptions(
            *args[22:_FP8_WIDTH_ARG],
            self.fused_nope,
            *args[_FP8_WIDTH_ARG + 1 :],
            self.nz,
            True,
            False,
        )
        _run_phases(
            _WindowInputs(*args[:9], *args[10:12], args[9]),
            _WindowWorkspace(args[12], *args[14:21], args[13], args[21], None, True),
            options,
            self.profile,
        )

    @_surface_signature(3)
    def run_hif8(self, *args):
        # Mode 3 adds the per-core amax workspace at 22, moving the first scalar to 23.
        # First pass and checkpoint replay must use the same static window width.
        width = (
            self.fused_nope
            if const_expr(self.profile == GENERIC_PROFILE)
            else args[_HIF8_WIDTH_ARG]
        )
        options = _WindowOptions(
            *args[23:_HIF8_WIDTH_ARG],
            width,
            *args[_HIF8_WIDTH_ARG + 1 : -1],
            self.nz,
            False,
            True,
            qa_address=args[-1],
        )
        _run_phases(
            _WindowInputs(*args[:9], *args[10:12], args[9]),
            _WindowWorkspace(
                args[12], *args[14:21], args[13], args[21], args[22], True
            ),
            options,
            self.profile,
        )


@jit
def normalize_four_qa_parts(
    raw,
    gamma,
    cq,
    tokens,
    rows,
    epsilon,
    scale,
    block,
    blocks,
):
    columns = cq.shape[1]
    row_tiler = make_tiler((1, columns), alignment=(1, 64))
    left_channel = RingBuffer(
        MemLoc.UB, dtypes.float32, make_layout((1, columns)), depth=1
    )
    right_channel = RingBuffer(
        MemLoc.UB, dtypes.float32, make_layout((1, columns)), depth=1
    )
    third_channel = RingBuffer(
        MemLoc.UB, dtypes.float32, make_layout((1, columns)), depth=1
    )
    fourth_channel = RingBuffer(
        MemLoc.UB, dtypes.float32, make_layout((1, columns)), depth=1
    )
    gamma_channel = RingBuffer(
        MemLoc.UB, dtypes.float32, make_layout((1, columns)), depth=1
    )
    output_channel = RingBuffer(
        MemLoc.UB, dtypes.bfloat16, make_layout((1, columns)), depth=1
    )
    scalar = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, 16)))
    mem_copy(gamma_channel.next_write(), tile_slice(gamma, row_tiler, (0, 0)))
    gamma_read = gamma_channel.next_read()
    for token in cannbotdsl.range(block, tokens, blocks):
        mem_copy(left_channel.next_write(), tile_slice(raw, row_tiler, (token, 0)))
        mem_copy(
            right_channel.next_write(),
            tile_slice(raw, row_tiler, (token + rows, 0)),
        )
        mem_copy(
            third_channel.next_write(),
            tile_slice(raw, row_tiler, (token + 2 * rows, 0)),
        )
        mem_copy(
            fourth_channel.next_write(),
            tile_slice(raw, row_tiler, (token + 3 * rows, 0)),
        )
        third = third_channel.next_read()
        fourth = fourth_channel.next_read()
        left = left_channel.next_read()
        right = right_channel.next_read()
        with vf(mode="simd"):
            one = update_mask(1, elem_bits=32)[0]
            sum_square = vdups(0.0, dtypes.float32, mask=one)
            scaled = vdups(0.0, dtypes.float32, mask=one)
            for offset in range_constexpr(0, columns, 64):
                first_pair = vadd(
                    vload(left, offset), vload(right, offset), mask=full_mask()
                )
                second_pair = vadd(
                    vload(third, offset), vload(fourth, offset), mask=full_mask()
                )
                value = vadd(first_pair, second_pair, mask=full_mask())
                value = vcast(
                    value,
                    dtypes.bfloat16,
                    mask=full_mask(),
                    rounding=RoundingMode.RN,
                )
                value = vcast(value, dtypes.float32, mask=full_mask())
                vstore(left, offset, value, full_mask())
                sum_square = _rms_square_sum(sum_square, value, one)
                scaled = _rms_square_sum(
                    scaled, vmuls(value, RMS_DOWN, mask=full_mask()), one
                )
            root = _rms_root(
                sum_square, scaled, 1.0 / dtypes.float32(columns), epsilon, one
            )
            vstore_first(scalar, 0, root)
            vmem_bar(mode="vst_vld")
        write = output_channel.next_write()
        with vf(mode="simd"):
            divisor = vload_broadcast(scalar, 0)
            for offset in range_constexpr(0, columns, 64):
                normalized = vdiv(
                    vload(left, offset),
                    divisor,
                    mask=full_mask(),
                    precision_mode=True,
                )
                normalized = vmul(
                    normalized, vload(gamma_read, offset), mask=full_mask()
                )
                normalized = vmuls(normalized, scale, mask=full_mask())
                packed = vcast(
                    normalized,
                    dtypes.bfloat16,
                    mask=full_mask(),
                    rounding=RoundingMode.RN,
                )
                vstore_pack(
                    write,
                    offset,
                    packed,
                    full_mask(),
                    pack_mode=PackMode.B32_TO_B16,
                )
            vmem_bar(mode="vst_vld")
        output = output_channel.next_read()
        mem_copy(tile_slice(cq, row_tiler, (token, 0)), output)


class MlaPrologLauncher:
    # kernel_config is compile-time only. The last runtime argument is core_num.
    @host
    @_surface_signature(0, host_surface=True)
    def run(self, kernel_config, *args):
        MlaPrologKernel(*kernel_config[:2])[args[-1]].run(*args[:-1])

    # Modes 0 and 1 share the runtime ABI but specialize different KV cache code.
    @host
    @_surface_signature(1, host_surface=True)
    def run_kv_fp8(self, kernel_config, *args):
        MlaPrologKernel(*kernel_config[:2])[args[-1]].run(*args[:-1])

    @host
    @_surface_signature(2, host_surface=True)
    def run_fp8(self, kernel_config, *args):
        MlaPrologKernel(*kernel_config[:3])[args[-1]].run_fp8(*args[:-1])

    @host
    @_surface_signature(3, host_surface=True)
    def run_hif8(self, kernel_config, *args):
        MlaPrologKernel(*kernel_config[:3])[args[-1]].run_hif8(*args[:-1])


TOKEN_PROFILE_BOUNDS = {
    1: (1, 1),
    8: (2, 8),
    16: (9, 16),
    32: (17, 32),
    64: (33, 64),
    128: (65, 128),
}

GENERIC_PROFILE = 0
PREFILL_ROWS = 128
TOKEN_PROFILES = (*TOKEN_PROFILE_BOUNDS, GENERIC_PROFILE)
L1_BYTES = 512 * 1024
L0A_BYTES = 64 * 1024
L0B_BYTES = 64 * 1024
L0C_BYTES = 256 * 1024

# Reserve 8 KiB of headroom against arch92's 384 KiB UB.
ARCH92_USABLE_UB_BYTES = (384 - 8) * 1024
L2_BYTES = 128 * 1024 * 1024
Q_LORA_VALUES = (640, 1024, 1536, 2048)
HEADS_DOMAIN_MAX = 128
ITEM_A16 = 2
ITEM_F32 = 4
FRONT_BASE_N = 128
FRONT_PARTIAL_BYTES = 64 * 1024
_QA_MAX_PARTS = FRONT_PARTIAL_BYTES // (min(Q_LORA_VALUES) * ITEM_F32)
_CKV_MAX_PARTS = FRONT_PARTIAL_BYTES // (KV_LORA * ITEM_F32)
FRONT_INPUT_BYTES = 2 * FRONT_PARTIAL_BYTES
# Host scheduling limit for a full row of K panels, before UB striping.
QA_WIDE_PARTIAL_BYTES = 144 * 1024
# Prefer at most 32 BF16 K16 updates per Cube accumulator before merging
# partials in FP32. Long sums lose low bits near cancellation in the returned QR.
QR_MAX_PARTIAL_K = 512


class CompileKey(NamedTuple):
    fmt: str
    qkv_quant_mode: int
    q_lora: int
    profile: int
    window_head_width: int = -1


@dataclass(frozen=True)
class _SchedulePlan:
    fmt: str
    qkv_quant_mode: int
    rope_active: bool
    return_qr: bool
    profile: int
    shapes: tuple = ()
    qb_columns: int = 0
    front_split: tuple = (False, False)
    fused_nope: int = 0
    front_widths: tuple = (64, 64)
    wkb_columns: int = 0
    window_rows: int = PREFILL_ROWS
    qa_reuse_a: bool = False
    qb_reuse_a: bool = False


def _window_rows_options(key):
    options = (PREFILL_ROWS,)
    generic = key.fmt in ("nd", "nz") and key.profile == GENERIC_PROFILE
    if generic and key.qkv_quant_mode == 0 and not key.fused_nope:
        options = (PREFILL_ROWS, 2 * PREFILL_ROWS)
        if key.fmt == "nz" and key.shapes and 1 <= key.shapes[3] <= 8:
            options = (PREFILL_ROWS, 2 * PREFILL_ROWS, 4 * PREFILL_ROWS)
    return options


def _select_window_rows(meta, key, cores):
    # On 64 MIX pairs, four M128 tiles expose more parallel work for small
    # NZ heads. Composite windows must consist entirely of full row tiles.
    for rows in reversed(_window_rows_options(key)):
        if rows > 2 * PREFILL_ROWS and cores != 64:
            continue
        if meta.tokens >= rows and meta.tokens % rows == 0:
            return rows
    return PREFILL_ROWS


def _can_reuse_qa(key):
    compact_head = key.profile == COMPACT_HEAD_ROWS and _compact_head_b0_allowed(key)
    if compact_head and key.front_split[0] and key.front_widths[0] == CUBE_BN:
        dim, q_lora, _, _, _ = key.shapes
        groups, tail = divmod(q_lora, 2 * CUBE_BN)
        if groups and not tail and 64 % groups == 0:
            parts = 64 // groups
            if (
                dim % (parts * CUBE_BK) == 0
                and q_lora * parts * ITEM_F32 <= FRONT_PARTIAL_BYTES
            ):
                return True
    generic_nz = key.fmt == "nz" and key.profile == GENERIC_PROFILE and key.shapes
    staged_bf16 = generic_nz and key.qkv_quant_mode == 0 and not key.fused_nope
    if staged_bf16 and key.window_rows == 2 * PREFILL_ROWS and key.front_split[0]:
        _, q_lora, _, heads, _ = key.shapes
        width = key.front_widths[0]
        if 8 < heads <= 32 and width in (96, 128) and q_lora % (2 * width) == 0:
            return True
    return False


def _select_qa_reuse_a(key, parts, single_n, cores):
    if cores != 64 or not _can_reuse_qa(key) or single_n != key.front_widths[0]:
        return False
    dim, q_lora, _, _, _ = key.shapes
    if key.profile == COMPACT_HEAD_ROWS:
        return parts * (q_lora // single_n) == cores
    panel_k = CUBE_BK if single_n == 128 else NZ_PANEL_K
    tasks = (key.window_rows // PREFILL_ROWS) * parts * (q_lora // (2 * single_n))
    # Assign one pair per core and keep exact K panels within each split.
    return tasks == cores and dim % (parts * panel_k) == 0


def _can_reuse_qb(key):
    generic_nz = key.fmt == "nz" and key.profile == GENERIC_PROFILE and key.shapes
    staged_bf16 = generic_nz and key.qkv_quant_mode == 0 and not key.fused_nope
    if staged_bf16 and key.window_rows == 2 * PREFILL_ROWS:
        _, q_lora, kvr, heads, nope = key.shapes
        rows_qb = heads * (nope + kvr - KV_LORA)
        width = key.qb_columns or nz_qb_tile_width(rows_qb, heads, key.qkv_quant_mode)
        # Two M128 tiles and 64 column tiles give exactly 64 paired tasks.
        if width == 96 and rows_qb == 64 * width and q_lora % CUBE_BK == 0:
            return True
    return False


def _select_wkb_columns(meta, cores, key):
    # Both weight formats use ND BF16 WKB. The unfused generic profile supports N256.
    if key.fmt not in ("nd", "nz") or key.profile != GENERIC_PROFILE or key.fused_nope:
        return 0
    # A complete wider window shares the owner grid across all of its M128 tiles.
    # Widen N only if the grid stays full and the busiest core's work does not grow.
    head_tiles = (key.window_rows // PREFILL_ROWS) * meta.heads
    wide_tasks = 2 * head_tiles
    if (
        meta.tokens > PREFILL_ROWS
        and wide_tasks >= cores
        and 2 * _ceil_div(wide_tasks, cores) <= _ceil_div(2 * wide_tasks, cores)
    ):
        return 256
    return 0


def _wkb_resource_bytes(bm, columns):
    return dict(
        l1=2 * BKW * (bm + columns) * ITEM_A16,
        l0a=bm * BKW * ITEM_A16,
        l0b=columns * BKW * ITEM_A16,
        l0c=2 * bm * columns * ITEM_F32,
    )


def _head_fits(bm, nope):
    rows = max(CUBE_M_ALIGNMENT, bm)
    width = nope + (0 if nope == 256 else ROPE_DIM_MAX)
    if rows > 64:
        _, l1_bytes = _wide_head_l1_plan(rows, nope, width)
    else:
        l1_elements = rows * (Q_LORA_MAX + nope) + 2 * width * CUBE_BK + BKW * KV_LORA
        l1_bytes = l1_elements * ITEM_A16
    return (
        l1_bytes <= L1_BYTES
        and 2 * rows * CUBE_BK * ITEM_A16 <= L0A_BYTES
        and width * CUBE_BK * ITEM_A16 <= L0B_BYTES
        and (rows * width + min(rows, 64) * KV_LORA) * ITEM_F32 <= L0C_BYTES
    )


def _supports_fused_head(key, nope):
    # AutoBufferSync can fail on the fused FP8 64-column tail, even without RoPE.
    # Select staged QB/WKB before sizing the workspaces for ND and NZ.
    if key.qkv_quant_mode == 2 and nope in (128, 192):
        return False
    return _head_fits(key.profile or PREFILL_ROWS, nope)


def _fused_nope_options(plan):
    if plan.shapes:
        widths = (plan.shapes[-1],)
    else:
        widths = (128, 192) if plan.rope_active else (128, 192, 256)
    return (0,) + tuple(nope for nope in widths if _supports_fused_head(plan, nope))


def _compact_head_b0_allowed(key):
    return (
        key.fmt == "nz"
        and bool(key.shapes)
        and key.shapes[-1] == 128
        and key.fused_nope == 128
        and key.qkv_quant_mode == 0
        and not key.rope_active
        and not key.return_qr
    )


# Host tiling follows CalcSplitKnGroups in mla_prolog/op_host/mla_prolog_kn_search.h.
class _KnCandidate(NamedTuple):
    n_groups: int
    k_groups: int
    blocks: int
    aligned: bool
    load: int
    fix: int
    mac: int


def _ceil_div(a, b):
    return (a + b - 1) // b


@lru_cache(maxsize=2048)
def _kn_candidates(n, k, m, dtype_bytes, mx):
    base_n = 64 if mx else FRONT_BASE_N
    base_k = 256 if dtype_bytes == 1 else 128
    fractal = 32 // dtype_bytes
    align_k = 256 if mx else 32
    # Single-buffer L1 budgets. MX weights reserve half of the B partition for scales.
    l1_a = 128 * 1024
    l1_b = 64 * 1024 if mx else 128 * 1024
    m_aligned = _ceil_div(m, 16) * 16
    steps_a = l1_a // (m_aligned * base_k * dtype_bytes)
    steps_b = l1_b // (base_n * base_k * dtype_bytes)

    # KnDeriveK. For each legal kg retain the L1 alignment and A reuse
    # information shared by all N groups. Each row of FP32 partials fits 64 KiB.
    k_slices = []
    for kg in range(1, FRONT_PARTIAL_BYTES // (n * ITEM_F32) + 1):
        single_k = _ceil_div(k, kg)
        if single_k % align_k or k - (kg - 1) * single_k < align_k:
            continue
        step = max(1, min(steps_a, steps_b, _ceil_div(single_k, base_k))) * base_k
        aligned = single_k % 256 == 0 and (single_k < step or step % 256 == 0)
        reuse_a = single_k <= step and m * single_k * dtype_bytes <= l1_a
        k_slices.append((kg, single_k, aligned, reuse_a))

    candidates = []
    # The Ascend C search permits at most 32 N groups, each at least 64 columns wide.
    for ng in range(1, min(32, n // 64) + 1):
        single_n = n // ng
        if n % ng or single_n % fractal:
            continue
        for kg, single_k, aligned, reuse_a in k_slices:
            a_loads = 1 if reuse_a else _ceil_div(single_n, base_n)
            if dtype_bytes == ITEM_A16 and not mx:
                # Each compact output tile reloads A unless the kernel uses the resident slab.
                a_loads = single_n // _front_tile_width(single_n)
            load = (m * a_loads + single_n) * single_k * dtype_bytes
            result_bytes = ITEM_A16 if kg == 1 and dtype_bytes == ITEM_A16 else ITEM_F32
            blocks = ng * kg
            candidates.append(
                _KnCandidate(
                    ng,
                    kg,
                    blocks,
                    aligned,
                    load,
                    m * single_n * result_bytes,
                    m_aligned * single_n * single_k // 32,
                )  # 32 MACs per byte-equivalent.
            )
    return candidates


def _kn_dominates(a, b):
    # Both AIV read bytes and vector adds are monotone in kg for a fixed
    # shape and positive AIV quota. Comparing kg covers both Pareto axes.
    if not (
        a.load <= b.load
        and a.fix <= b.fix
        and a.mac <= b.mac
        and a.k_groups <= b.k_groups
        and a.aligned >= b.aligned
    ):
        return False
    return (a.load, a.fix, a.mac, a.k_groups, a.aligned) != (
        b.load,
        b.fix,
        b.mac,
        b.k_groups,
        b.aligned,
    )


def _kn_rank(candidate, partial_bytes, dtype_bytes):
    if candidate.k_groups == 1 and dtype_bytes == ITEM_A16:
        partial_bytes //= 2
    objective = (
        max(candidate.load, candidate.fix, candidate.mac)
        + candidate.k_groups * partial_bytes
    )
    return objective, not candidate.aligned, -candidate.blocks, candidate.n_groups


@lru_cache(maxsize=8192)
def _select_front_kn(
    n_size,
    k_size,
    m_size,
    dtype_bytes,
    mx,
    cores,
    vector_cores=None,
    *,
    max_partial_k=None,
    min_partial_k=None,
):
    """Return (columns per N group, K groups), or None when no split is legal."""
    if vector_cores is None:
        vector_cores = cores
    selected = None
    if min(n_size, k_size, m_size, cores, vector_cores) <= 0 or dtype_bytes not in (
        1,
        2,
    ):
        return selected
    if mx and k_size % 64:
        return selected
    pool = _kn_candidates(n_size, k_size, m_size, dtype_bytes, mx)
    # Match the 256-entry candidate array in mla_prolog_kn_search.h, including enumeration order.
    eligible = [c for c in pool if c.blocks <= cores][:256]
    if min_partial_k is not None:
        eligible = [
            c for c in eligible if c.k_groups * min_partial_k <= k_size
        ] or eligible
    partial_bytes = _ceil_div(m_size, min(m_size, vector_cores)) * n_size * ITEM_F32
    if max_partial_k is not None and eligible:
        short = [c for c in eligible if k_size <= c.k_groups * max_partial_k]
        if not short:
            # QR is visible to the caller. When UB cannot fit enough partials,
            # shorten the accumulation as far as the same Cube budget permits.
            best = min(eligible, key=lambda c: _kn_rank(c, partial_bytes, dtype_bytes))
            budget = max(best.load, best.fix, best.mac)
            affordable = [c for c in eligible if max(c.load, c.fix, c.mac) <= budget]
            parts = max(c.k_groups for c in affordable)
            short = [c for c in affordable if c.k_groups == parts]
        eligible = short

    # Testing the candidates in KnBetter order gives the same first
    # nondominated candidate as KnMarkDominated followed by KnPickBest.
    for candidate in sorted(
        eligible, key=lambda c: _kn_rank(c, partial_bytes, dtype_bytes)
    ):
        if not any(_kn_dominates(other, candidate) for other in eligible):
            selected = (n_size // candidate.n_groups, candidate.k_groups)
            break
    return selected


def _front_tile_width(single_n):
    # The host owns one logical N group per worker. Inside that group,
    # reuse a bounded L0B tile dividing the group's full width.
    for width in (128, 96, 80, 64, 16):
        if single_n % width == 0:
            return width
    raise ValueError(f"front projection width {single_n} is not BF16 fractal-aligned")


def _front_plan(
    dim,
    q_lora,
    kvr,
    rows,
    cores,
    *,
    qa_max_partial_k=None,
    kva_min_partial_k=None,
    kva_max_partial_k=None,
):
    qa_n, qa_k = _select_front_kn(
        q_lora, dim, rows, 2, False, cores, max_partial_k=qa_max_partial_k
    )
    kva_n, kva_k = _select_front_kn(
        kvr,
        dim,
        rows,
        2,
        False,
        cores,
        min_partial_k=kva_min_partial_k,
        max_partial_k=kva_max_partial_k,
    )
    return (qa_k, qa_n), (kva_k, kva_n)


def _select_qb_columns(rows_qb, heads, cores):
    if type(cores) is not int or cores <= 0:
        raise ValueError("cores must be a positive integer")
    current = nz_qb_tile_width(rows_qb, heads, 0)
    if current <= CUBE_BK or rows_qb % CUBE_BK:
        return 0
    current_tasks = rows_qb // current
    narrow_tasks = rows_qb // CUBE_BK
    current_peak = (current_tasks + cores - 1) // cores * current
    narrow_peak = (narrow_tasks + cores - 1) // cores * CUBE_BK
    return CUBE_BK if narrow_peak < current_peak else 0


def token_profile(tokens):
    for capacity, (lower, upper) in TOKEN_PROFILE_BOUNDS.items():
        if lower <= tokens <= upper:
            return capacity
    return GENERIC_PROFILE


def assert_resource_budget(bm):
    # Counts below include both slots when an operand or result is double-buffered.
    front_l1 = bm * CUBE_BK * ITEM_A16 * 2 + CUBE_BN * CUBE_BK * ITEM_A16 * 2
    qb_columns = QB_COLUMNS
    qb_l1 = bm * CUBE_BK * ITEM_A16 * 2 + qb_columns * CUBE_BK * ITEM_A16 * 2
    wkb_l1 = bm * BKW * ITEM_A16 * 2 + BKW * 128 * ITEM_A16 * 2
    assert front_l1 <= L1_BYTES, "front projection L1 budget exceeded"
    assert qb_l1 <= L1_BYTES, "QB projection L1 budget exceeded"
    assert wkb_l1 <= L1_BYTES, "wkb projection L1 budget exceeded"
    front_l0a = bm * CUBE_BK * ITEM_A16 * 2
    front_l0b = CUBE_BK * CUBE_BN * ITEM_A16 * 2
    front_l0c = bm * CUBE_BN * ITEM_F32 * 2
    qb_l0a = bm * CUBE_BK * ITEM_A16
    qb_l0b = CUBE_BK * qb_columns * ITEM_A16
    qb_l0c = bm * qb_columns * ITEM_F32 * 2
    wkb_l0a = bm * BKW * ITEM_A16
    wkb_l0b = BKW * 128 * ITEM_A16
    wkb_l0c = bm * 128 * ITEM_F32 * 2
    assert front_l0a <= L0A_BYTES, "L0A budget exceeded"
    assert front_l0b <= L0B_BYTES, "L0B budget exceeded"
    assert front_l0c <= L0C_BYTES, "L0C budget exceeded"
    assert qb_l0a <= L0A_BYTES, "QB L0A budget exceeded"
    assert qb_l0b <= L0B_BYTES, "QB L0B budget exceeded"
    assert qb_l0c <= L0C_BYTES, "QB L0C budget exceeded"
    assert wkb_l0a <= L0A_BYTES, "wkb L0A budget exceeded"
    assert wkb_l0b <= L0B_BYTES, "wkb L0B budget exceeded"
    assert wkb_l0c <= L0C_BYTES, "wkb L0C budget exceeded"
    if bm <= 64:
        rows = max(bm, CUBE_M_ALIGNMENT)
        head_l0b = _head_wkb_columns(bm, 128, True) * BKW * ITEM_A16
        wkb_l1 = 2 * BKW * (rows + KV_LORA) * ITEM_A16
        wkb_l0c = 2 * rows * KV_LORA * ITEM_F32
        assert head_l0b <= L0B_BYTES, "small-head MM4 L0B budget exceeded"
        assert wkb_l1 <= L1_BYTES, "full-head WKB L1 budget exceeded"
        assert wkb_l0c <= L0C_BYTES, "full-head WKB L0C budget exceeded"
    # Wide M128 QA gathers one stripe, not the entire split row.
    assert 64 * KV_LORA * ITEM_F32 <= FRONT_INPUT_BYTES
    qa_ub = (
        FRONT_INPUT_BYTES
        + Q_LORA_MAX * ITEM_F32 * 2
        + Q_LORA_MAX * ITEM_F32  # Gamma; normalized rows are written directly as BF16.
        + Q_LORA_MAX * ITEM_A16 * 2
        + SCALE_ROW_FLOATS * ITEM_F32
    )
    if bm <= 8:
        qa_ub += Q_LORA_MAX * ITEM_F32 + _QA_MAX_PARTS * VECTOR_SEG * ITEM_F32
        qa_ub += (VECTOR_SEG + 1) * 16 * ITEM_A16
    rope_ub = (
        VECTOR_SEG * ITEM_A16 * 2
        + 2 * VECTOR_SEG * ITEM_F32 * 2
        + 2 * PAD_SEG * ITEM_F32
    )
    kv_ub = (
        FRONT_INPUT_BYTES
        + KVR_MAX * ITEM_F32 * 2
        + KV_LORA * ITEM_F32
        + KVR_MAX * ITEM_A16 * 2
        + 2 * _ceil_align(DTILE_MAX, 32)  # Two independently aligned FP8 payload slots.
        + KVR_MAX * 2  # Double-buffered E4M3FN payload (one byte per element).
        + KVR_MAX * 2  # Double-buffered HiF8 payload.
        + (64 + 8) * ITEM_F32  # KvChain.scalar and scale_ub.
        + (VECTOR_SEG + 1) * VECTOR_SEG * ITEM_A16
        + 2 * VECTOR_SEG * ITEM_F32  # KR recovery.
        + KV_LORA * ITEM_F32
        + _CKV_MAX_PARTS * VECTOR_SEG * ITEM_F32
        + (VECTOR_SEG + 1) * 16 * ITEM_A16  # CKV retry row, partials and K16 panel.
        + rope_ub
    )
    tail_ub = (
        2 * (VECTOR_SEG * ITEM_F32 * 2) + 2 * (VECTOR_SEG * ITEM_A16 * 2) + rope_ub
    )
    fp8_quant_ub_bytes = (
        256 * ITEM_F32 * 2
        + 256 * ITEM_A16 * 2
        + VECTOR_SEG * ITEM_F32 * 2
        + rope_ub
        + KVR_MAX * ITEM_F32 * 2
        + KVR_MAX * 2
        + 64 * ITEM_F32
    )
    hif8_quant_ub_bytes = (
        KVR_MAX * ITEM_F32 * 2
        + 64 * ITEM_F32
        + KVR_MAX * ITEM_F32 * 2
        + 64 * ITEM_F32
        + KVR_MAX * 2
        + 64 * ITEM_F32
    )
    head_rows = min(bm, 64)
    head_ub = head_rows * (
        KVR_MAX * (ITEM_F32 + 1) + ROPE_DIM_MAX * ITEM_A16 + SCALE_ROW_FLOATS * ITEM_F32
    )
    head_ub += 2 * bm * ROPE_DIM_MAX * ITEM_A16
    # Small-M BF16 heads use two raw slots and one tail slot; quantized heads use one raw slot.
    bf16_raw_depth = 2 if 8 <= bm <= 32 else 1
    bf16_head_ub = (
        head_rows * ROPE_DIM_MAX * ITEM_A16 * (bf16_raw_depth + 1)
        + 2 * bm * ROPE_DIM_MAX * ITEM_A16
    )
    head_ub = max(head_ub, bf16_head_ub)
    # _run_head_projection drains Vector and rewinds before allocating HeadOutput.
    # The overlapping BF16 No-RoPE path uses only Cube storage for the head.
    reported_ub = cannbotdsl.get_mem_size("ub")
    ub_bytes = min(reported_ub or ARCH92_USABLE_UB_BYTES, ARCH92_USABLE_UB_BYTES)
    for stage, required in (
        ("QA norm", qa_ub),
        ("KV chain", kv_ub),
        ("fused Q", head_ub),
        ("q tail", tail_ub),
        ("mode-2 quantization", fp8_quant_ub_bytes),
        ("mode-3 global amax", hif8_quant_ub_bytes),
    ):
        assert required <= ub_bytes, (
            f"{stage} UB budget exceeded (bm={bm}, required={required} B, "
            f"available={ub_bytes} B, SDK reported={reported_ub} B)"
        )
    return True


def assert_b0_resource_matrix():
    for profile in TOKEN_PROFILES:
        bm = 128 if profile == GENERIC_PROFILE else profile
        assert_resource_budget(bm)
        a_slab = bm * Q_LORA_MAX * ITEM_A16
        assert a_slab <= L2_BYTES, "QB A slab exceeds L2 residency"
        for q_lora in Q_LORA_VALUES:
            for rope_dim in (ROPE_DIM_MAX, 0):
                kvr = KV_LORA + rope_dim
                front_width = nz_front_tile_width(q_lora, kvr)
                for dn in (128, 192) if rope_dim else (256,):
                    for heads in (1, HEADS_DOMAIN_MAX):
                        rows_qb = heads * (dn + rope_dim)
                        wqb_width = nz_tile_width(rows_qb)
                        assert_nz_resource_budget(bm, (front_width, wqb_width))
    return True


def assert_nz_resource_budget(bm, widths, panel_k=CUBE_BK):
    for width in widths:
        l1 = bm * panel_k * ITEM_A16 * 2 + width * panel_k * ITEM_A16 * 2
        assert l1 <= L1_BYTES, "NZ projection L1 budget exceeded"
        l0a = bm * CUBE_BK * ITEM_A16 * 2
        l0b = CUBE_BK * width * ITEM_A16 * (1 if width > 128 else 2)
        l0c = bm * width * ITEM_F32 * 2
        assert l0a <= L0A_BYTES, "NZ projection L0A budget exceeded"
        assert l0b <= L0B_BYTES, "NZ projection L0B budget exceeded"
        assert l0c <= L0C_BYTES, "NZ projection L0C budget exceeded"
    return True


def native_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def native_resource(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Invalid MLA Native resource: {relative!r}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def native_read_checked(root, relative, files):
    path = native_resource(root, relative)
    checksum = native_sha(path)
    expected = files.get(relative)
    if checksum != expected:
        raise ValueError(
            f"MLA Native metadata SHA mismatch for {relative!r} must be {expected!r}, got {checksum!r}"
        )
    return json.loads(path.read_text(encoding="utf8"))


@lru_cache(maxsize=None)
def native_catalog(source_file, operator):
    source = Path(source_file).resolve()
    root = source.parent / "_native"
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf8"))
    if manifest["target"] != "dav-9201":
        raise ValueError(
            f"MLA Native target mismatch. Expected dav-9201, got {manifest['target']!r}"
        )
    metadata = native_read_checked(
        root, f"operators/{operator}/operator.json", manifest["files"]
    )
    source_sha = native_sha(source)
    programs = {}
    for entry in metadata.get("mla_dispatch", ()):
        if entry["source_sha256"] != source_sha:
            continue
        if entry["schema_version"] != 1:
            raise ValueError(
                f"Unsupported MLA Native dispatch schema. Expected 1, got {entry['schema_version']!r}"
            )
        token, binary_key = entry["compile_key"], entry["binary_key"]
        if token in programs and programs[token] != binary_key:
            raise ValueError(
                f"Conflicting MLA Native compile key {token!r} maps to both {programs[token]!r} and {binary_key!r}"
            )
        programs[token] = binary_key
    native_index = (
        native_read_checked(root, manifest["index"], manifest["files"])
        if programs
        else None
    )
    return root, manifest, programs, native_index


def load_native_program(source_file, operator, compile_key):
    """Prefer an indexed Native; an absent resource or key uses the original builder."""
    try:
        return indexed_native_program(source_file, operator, compile_key)
    except FileNotFoundError:
        return None


def indexed_native_program(source_file, operator, compile_key):
    root, manifest, programs, native_index = native_catalog(
        str(Path(source_file).resolve()), operator
    )
    binary_key = programs.get(compile_key)
    if binary_key is None:
        return None
    indexed = native_index.get(binary_key)
    if indexed is None:
        return None
    descriptor = indexed["descriptor"]
    if not descriptor.startswith(f"operators/{operator}/variants/"):
        raise ValueError(
            f"MLA Native operator/descriptor mismatch. Descriptor {descriptor!r} must be under "
            f"operators/{operator}/variants/"
        )
    variant = native_read_checked(root, descriptor, manifest["files"])
    if variant["binary_key"] != binary_key or variant["target"] != manifest["target"]:
        raise ValueError(
            f"MLA Native variant identity mismatch. Expected {binary_key!r} for {manifest['target']!r}, "
            f"got key={variant['binary_key']!r}, target={variant['target']!r}"
        )
    binary = native_resource(root, variant["binary"])
    sidecar = native_resource(root, variant["sidecar"])
    if sidecar != Path(str(binary) + ".meta.json"):
        raise ValueError(
            f"MLA Native sidecar path mismatch. Expected {binary.name}.meta.json next to the binary, "
            f"got {sidecar.name!r} (file name only)"
        )
    metadata = native_read_checked(root, variant["sidecar"], manifest["files"])
    contract_digest = variant["key_inputs"]["call_contract_sha256"]
    if metadata["binary_sha256"] != manifest["files"].get(variant["binary"]):
        raise ValueError(
            f"MLA Native binary SHA metadata mismatch for {variant['binary']!r} must be "
            f"{manifest['files'].get(variant['binary'])!r}, "
            f"got {metadata['binary_sha256']!r}"
        )
    if metadata["host_abi_version"] != manifest["host_abi_version"]:
        raise ValueError(
            f"MLA Native ABI mismatch. Expected {manifest['host_abi_version']!r}, got {metadata['host_abi_version']!r}"
        )
    if metadata["contract_digest"] != contract_digest:
        raise ValueError(
            f"MLA Native call contract mismatch. Expected {contract_digest!r}, got {metadata['contract_digest']!r}"
        )
    program = cannbotdsl.load(str(binary))
    if (
        program.host_abi_version != manifest["host_abi_version"]
        or program.contract_digest != contract_digest
    ):
        abi, contract = program.host_abi_version, program.contract_digest
        program.close()
        raise ValueError(
            f"Loaded MLA Native ABI/contract mismatch. Expected {(manifest['host_abi_version'], contract_digest)!r}, "
            f"got {(abi, contract)!r}"
        )
    try:
        native_event("installed_hit", key=binary_key, binary_key_schema=1, reason=None)
    except OSError:
        program.close()
        raise
    return program


def _require_arch92():
    from cannbotdsl.core.toolchain.ascendc import resolve_npu_arch

    try:
        target = resolve_npu_arch()
    except ValueError as exc:
        raise ValueError(
            "MLA arch92 builds for dav-9201 (Ascend960DT/PR). For JIT, set "
            f"CANNBOTDSL_NPU_ARCH=dav-9201 before compilation. {exc}"
        ) from exc
    _require(
        target == "dav-9201",
        f"mla_prolog_v4 arch92 requires compilation target dav-9201, got {target!r}",
    )


@dataclass(frozen=True)
class _CompileDimensions:
    tokens: object
    dim: object
    q_lora: object
    kvr: object
    heads: object
    nope: object
    rows_qb: object
    blocks: object
    block_size: object


def _dims_for(key):
    heads = Dim("N", min=1, max=128)
    nope = Dim("Dn", min=128, max=256, multiple_of=64)
    kvr = Dim("Kvr", min=KV_LORA, max=KVR_MAX, multiple_of=ROPE_DIM_MAX)
    q_lora = (
        key.q_lora if key.fmt == "nz" else Dim("Ql", min=640, max=2048, multiple_of=128)
    )
    return _CompileDimensions(
        Dim("T", min=1),
        Dim("Dm", min=1024, max=8192, multiple_of=256),
        q_lora,
        kvr,
        heads,
        nope,
        heads * (nope + kvr - KV_LORA),
        Dim("Bn", min=1),
        Dim("Bs", min=16, max=1024, multiple_of=16),
    )


def _validate_compile_resources(key):
    assert_b0_resource_matrix()
    wkb = _wkb_resource_bytes(PREFILL_ROWS, 256)
    assert wkb["l1"] <= L1_BYTES, "N256 WKB L1 budget exceeded"
    assert wkb["l0a"] <= L0A_BYTES, "N256 WKB L0A budget exceeded"
    assert wkb["l0b"] <= L0B_BYTES, "N256 WKB L0B budget exceeded"
    assert wkb["l0c"] <= L0C_BYTES, "N256 WKB L0C budget exceeded"
    resident_l1 = (
        PREFILL_ROWS * 1024 + 2 * PREFILL_ROWS * CUBE_BK + 2 * 128 * CUBE_BK
    ) * ITEM_A16
    assert resident_l1 <= L1_BYTES, "resident front projection L1 budget exceeded"
    for bm in (1, 8, 16, 32, 64, PREFILL_ROWS):
        front_panel = 512 if key.fmt == "nz" and bm <= 8 else NZ_PANEL_K
        assert_nz_resource_budget(bm, (16, 64, 80, 96, 128), front_panel)
        if key.fmt == "nz":
            qb_widths = (
                (64, 96, 128, 192, 256) if key.qkv_quant_mode == 0 else (64, 96, 128)
            )
            for width in qb_widths:
                panel = (
                    (512 if width <= 192 else NZ_PANEL_K)
                    if bm <= QB_WIDE_PANEL_MAX_ROWS and key.q_lora != 640
                    else NZ_PANEL_K
                    if bm <= QB_MEDIUM_PANEL_MAX_ROWS
                    and key.q_lora != 640
                    and key.qkv_quant_mode == 0
                    else CUBE_BK
                )
                assert_nz_resource_budget(bm, (width,), panel)
    if key.fmt == "nz" and key.qkv_quant_mode == 0:
        for width in (CUBE_BN, BKW):
            assert 2 * (COMPACT_HEAD_ROWS + 2 * width) * CUBE_BK * ITEM_A16 <= L1_BYTES
        for width, panel in ((96, NZ_PANEL_K), (128, CUBE_BK), (96, CUBE_BK)):
            paired_l1 = 2 * (PREFILL_ROWS + 2 * width) * panel * ITEM_A16
            assert paired_l1 <= L1_BYTES, "paired front/QB L1 budget exceeded"
        if key.q_lora in (1536, 2048):
            max_width = 256
            group_width = QB_GROUP_HEADS * max_width
            assert 2 * group_width * CUBE_BK * ITEM_A16 <= L1_BYTES, (
                "grouped QB L1 budget exceeded"
            )
            assert CUBE_M_ALIGNMENT * key.q_lora * ITEM_A16 <= L0A_BYTES, (
                "grouped QB L0A budget exceeded"
            )
            assert max_width * CUBE_BK * ITEM_A16 <= L0B_BYTES, (
                "grouped QB L0B budget exceeded"
            )
            assert CUBE_M_ALIGNMENT * group_width * ITEM_F32 <= L0C_BYTES, (
                "grouped QB L0C budget exceeded"
            )


def _device_profiles(key):
    profiles = TOKEN_PROFILES
    if key.fmt == "nz" and key.qkv_quant_mode == 0:
        profiles = (*profiles, COMPACT_HEAD_ROWS)
    return profiles


def _static_head_width(key):
    # A dynamic FP8 key would also trace the unsupported fused tail branches.
    return key.qkv_quant_mode == 2 or (
        key.qkv_quant_mode == 3 and key.profile == GENERIC_PROFILE
    )


def build_program(key):
    _require_arch92()
    if key.fmt not in ("nd", "nz") or key.qkv_quant_mode not in (0, 1, 2, 3):
        raise ValueError(f"unsupported compile key: {key}")
    if key.q_lora not in (Q_LORA_VALUES if key.fmt == "nz" else (0,)):
        raise ValueError(f"unsupported compile key: {key}")
    if key.profile not in _device_profiles(key):
        raise ValueError(f"unsupported token profile for {key}")
    if _static_head_width(key):
        widths = (0,) + tuple(
            nope for nope in (128, 192, 256) if _supports_fused_head(key, nope)
        )
        if key.window_head_width not in widths:
            raise ValueError(f"unsupported window head width for {key}")
    elif key.window_head_width != -1:
        raise ValueError(f"unexpected static window head width for {key}")
    _validate_compile_resources(key)
    d = _dims_for(key)
    mode = key.qkv_quant_mode
    nz = key.fmt == "nz"
    cache_dtype = (
        dtypes.bfloat16,
        dtypes.float8_e4m3fn,
        dtypes.float8_e4m3fn,
        dtypes.uint8,
    )[mode]
    q_dtype = (dtypes.bfloat16, dtypes.bfloat16, dtypes.float8_e4m3fn, dtypes.uint8)[
        mode
    ]
    cache_last_dim = dtile_for(d.kvr - KV_LORA) if mode == 1 else d.kvr
    spec = TensorSpec

    def weight(n, k):
        if nz:
            return spec((k, n), dtypes.bfloat16, storage_format="nz")
        return spec((n, k), dtypes.bfloat16)

    rope_rows = Dim("RopeRows", min=0)
    argument_specs = {
        "x": spec((d.tokens, d.dim), dtypes.bfloat16),
        "wqa": weight(d.q_lora, d.dim),
        "wqb": weight(d.rows_qb, d.q_lora),
        "wkva": weight(d.kvr, d.dim),
        "wkb": spec((d.heads, d.nope, KV_LORA), dtypes.bfloat16),
        "norm_weight_qa": spec((1, d.q_lora), dtypes.float32),
        "norm_weight_kva": spec((1, KV_LORA), dtypes.float32),
        "kv_cache": spec(
            (d.blocks, d.block_size, 1, cache_last_dim),
            cache_dtype,
            stride=(Dim("CacheStride", min=1), cache_last_dim, cache_last_dim, 1),
        ),
        "cache_index": spec((d.tokens,), dtypes.int64),
        "rope_sin": spec((rope_rows, ROPE_DIM_MAX), dtypes.bfloat16),
        "rope_cos": spec((rope_rows, ROPE_DIM_MAX), dtypes.bfloat16),
        "q": spec((d.tokens, d.heads, d.kvr), q_dtype),
        "qr": spec((Dim("QrRows", min=0), d.q_lora), dtypes.bfloat16),
        "ws_qa_raw": spec((Dim("QaRows", min=0), d.q_lora), dtypes.bfloat16),
        "ws_qa_fp32": spec((Dim("QaSplitRows", min=0), d.q_lora), dtypes.float32),
        "ws_kva_raw": spec((Dim("KvaRows", min=0), d.kvr), dtypes.bfloat16),
        "ws_kva_fp32": spec((Dim("KvaSplitRows", min=0), d.kvr), dtypes.float32),
        "ws_q_proj": spec((Dim("QbRows", min=0), d.rows_qb), dtypes.bfloat16),
        "ws_qb_aux": spec((Dim("ScratchRows", min=1), d.q_lora), dtypes.bfloat16),
    }
    if mode in _TENSOR_QUANT_MODES:
        argument_specs.update(
            quant_scale_kv=spec((1,), dtypes.float32),
            descale_q=spec(
                (d.tokens, d.heads, 1) if mode == 2 else (1,), dtypes.float32
            ),
            ws_q_fp=spec((Dim("QFpRows", min=0), d.heads, d.kvr), dtypes.float32),
        )
    if mode == 3:
        argument_specs["ws_amax"] = spec(
            (Dim("AmaxSlots", min=AMAX_VECTOR_LANES, multiple_of=AMAX_VECTOR_LANES),),
            dtypes.float32,
        )
    # Bind static schedule and NZ Ql to the symbol even when runtime arguments match.
    kernel_config = (nz, key.profile, key.window_head_width, key.q_lora)
    launcher = MlaPrologLauncher()
    entry = (
        launcher.run,
        launcher.run_kv_fp8,
        launcher.run_fp8,
        launcher.run_hif8,
    )[mode]
    return cannbotdsl.compile(
        entry,
        kernel_config,
        *(
            field.annotation
            if field.annotation is not Tensor
            else argument_specs[field.name]
            for field in _HOST_FIELDS[mode]
        ),
    )


def _compile_key(meta, plan):
    # Width 0 is a staged projection. -1 retains runtime selection.
    q_lora = meta.q_lora if plan.fmt == "nz" else 0
    width = plan.fused_nope if _static_head_width(plan) else -1
    return CompileKey(plan.fmt, plan.qkv_quant_mode, q_lora, plan.profile, width)


def _native_dispatch_key(key):
    return json.dumps(key, separators=(",", ":"))


_NATIVE_PROGRAMS = {}
_PROGRAM_LOCK = threading.Lock()


def get_program(key):
    if native_binary_mode() != "off":
        with _PROGRAM_LOCK:
            if key not in _NATIVE_PROGRAMS:
                _NATIVE_PROGRAMS[key] = load_native_program(
                    __file__, "mla_prolog_v4", _native_dispatch_key(key)
                )
            program = _NATIVE_PROGRAMS[key]
        if program is not None:
            return program
    # Use the same factory for SDK/OPP lookup and single-profile JIT on a miss.
    return compile_export_variant(*key)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True, eq=False, repr=False)
class _InputTensors:
    x: torch.Tensor
    wqa: torch.Tensor
    wqb: torch.Tensor
    wkva: torch.Tensor
    wkb: torch.Tensor
    norm_weight_qa: torch.Tensor
    norm_weight_kva: torch.Tensor
    kv_cache: torch.Tensor
    cache_index: torch.Tensor
    quant_scale_kv: Optional[torch.Tensor]
    rope_sin: Optional[torch.Tensor]
    rope_cos: Optional[torch.Tensor]


@dataclass(frozen=True)
class _Attributes:
    norm_eps: float
    qkv_quant_mode: int
    cache_mode: "CacheMode"
    qr_scale: float
    kvr_scale: float
    rope_mode: int
    return_qr: bool


@dataclass(frozen=True)
class _Metadata:
    tokens: int
    dim: int
    q_lora: int
    rows_qb: int
    kvr: int
    heads: int
    nope_dim: int
    rope_dim: int
    weight_format: str
    qkv_quant_mode: int
    rope_active: bool
    return_qr: bool


class CacheMode(Enum):
    PA_BSND = 0
    PA_NZ = 1


class QkvQuantMode(Enum):
    A16C16 = 0
    A16C8_KV_NOPE_FP8_E4M3_PER_TOKEN_GROUP_GROUP_SIZE_128_ROPE_BF16_SCALE_FLOAT_KV_CACHE_LAYOUT_N_NOPE_ROPE_SCALE = 1
    A8C8_Q_FP8_E4M3_PER_TOKEN_HEAD_KV_FP8_E4M3_PER_TENSOR = 2
    A8C8_QKV_HIFLOAT8_PER_TENSOR = 3


class RopeMode(Enum):
    NO_ROPE = 0
    ROPE_INTERLEAVE_HALF = 1
    ROPE_HALF = 2


def _mode_label(mode):
    return f"{mode.name} ({mode.value})"


def _mode_options(enum_type):
    return ", ".join(_mode_label(mode) for mode in enum_type)


_QKV_QUANT_MODE_VALUES = tuple(_m.value for _m in QkvQuantMode)
_CACHE_MODE_VALUES = tuple(_m.value for _m in CacheMode)
_ROPE_MODE_VALUES = tuple(_m.value for _m in RopeMode)


def validate_mode_enums(qkv_quant_mode, cache_mode, rope_mode):
    for name, value, enum_type in (
        ("qkv_quant_mode", qkv_quant_mode, QkvQuantMode),
        ("cache_mode", cache_mode, CacheMode),
        ("rope_mode", rope_mode, RopeMode),
    ):
        if not isinstance(value, enum_type):
            actual = describe_received_value(value)
            expected = _mode_options(enum_type)
            reject_input(
                "INVALID_TYPE",
                name,
                "error_with_invalid_attr",
                actual,
                f"{enum_type.__name__} enum from {expected}",
            )


def validate_return_qr(return_qr):
    if not isinstance(return_qr, bool):
        reject_input(
            "INVALID_TYPE",
            "return_qr",
            "error_for_invalid_value_with_reason",
            describe_received_value(return_qr),
            "return_qr must be bool (True or False)",
        )


def validate_scalar_types(norm_eps, qr_scale, kvr_scale):
    for name, value in (
        ("norm_eps", norm_eps),
        ("qr_scale", qr_scale),
        ("kvr_scale", kvr_scale),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            reject_input(
                "INVALID_TYPE",
                name,
                "error_for_invalid_value_with_reason",
                describe_received_value(value),
                "Expected an int or float that converts to a finite FP32 value greater than 0"
                if name == "norm_eps"
                else "Expected an int or float that converts to a finite FP32 value."
                " Zero and negative values are allowed",
            )


def describe_received_value(value):
    if value is None:
        return "None"
    kind = type(value)
    if isinstance(value, torch.Tensor):
        return f"type {kind.__name__}, shape={tuple(value.shape)}, dtype={value.dtype}"
    if isinstance(value, Enum):
        label = _mode_label(value) if type(value.value) is int else value.name
        return f"{kind.__name__}.{label}"
    scalar_types = (type(None), bool, int, float, complex, str, bytes)
    if kind is int and value.bit_length() > 4096:
        return f"type int, bit_length={value.bit_length()}"
    if kind in scalar_types:
        return f"type {kind.__name__}, value={reprlib.repr(value)}"
    if kind in (list, tuple):
        sample = kind(
            item
            if type(item) in scalar_types
            and (type(item) is not int or item.bit_length() <= 4096)
            else f"<{type(item).__name__}>"
            for item in value[:4]
        )
        suffix = f" (first 4 of {len(value)})" if len(value) > 4 else ""
        return f"type {kind.__name__}, value={reprlib.repr(sample)}{suffix}"
    return f"type {kind.__name__}"


def _dfx_text(value):
    kind = type(value)
    if kind is float or (kind is int and value.bit_length() <= 4096):
        return repr(value)
    if not isinstance(value, str):
        return f"{describe_received_value(value)} (converted to text for DFX)"
    compatible = value.encode("utf-8", errors="backslashreplace").decode("utf-8")
    if compatible != value:
        compatible += " (invalid Unicode escaped for DFX)"
    if "\x00" in compatible:
        compatible = compatible.replace("\x00", "<NUL>")
        compatible += " (contains a NUL character)"
    return compatible


def _make_validation_exception(code, message):
    return cannbotdsl.CANNBotError(code, _dfx_text(message), discover_source=False)


def host_validation_error(code, *, parameter, diagnostic):
    template, actual, guidance = diagnostic
    if not template.endswith("_with_reason"):
        guidance = f"Expected {guidance}"
    message = f"{parameter} received {actual}. {guidance}"
    error = _make_validation_exception(code, message)
    error._mla_input_diagnostic = (parameter, diagnostic)
    return error


def reject_input(code, parameter, template, actual, guidance):
    raise host_validation_error(
        code, parameter=parameter, diagnostic=(template, actual, guidance)
    )


def call_torch_with_dfx(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except (cannbotdsl.CANNBotError, RuntimeError) as error:
        diagnostic = vars(error).pop("_mla_input_diagnostic", None)
        if diagnostic is not None:
            _report_torch_validation(*diagnostic)
        raise


def _with_torch_dfx(function):
    @wraps(function)
    def dispatch(*args, **kwargs):
        return call_torch_with_dfx(function, *args, **kwargs)

    return dispatch


def _report_torch_validation(parameter, diagnostic):
    try:
        log = cannbotdsl.log
        template, *fields = diagnostic
        report = getattr(log, template)
        fields = [_dfx_text(value) for value in fields]
        report("mla_prolog_v4", _dfx_text(parameter), *fields, tag="mla_prolog_v4")
    except (AttributeError, RuntimeError, TypeError, ValueError):
        # Preserve the original exception if the framework logger is unavailable.
        pass


def require_shape_size(condition, parameter, actual, expected):
    if not condition:
        reject_input(
            "INVALID_ARGUMENT",
            parameter,
            "error_for_invalid_shapesize",
            actual,
            expected,
        )


def require_rank(name, value, rank, shape_description):
    if not isinstance(value, torch.Tensor):
        reject_input(
            "INVALID_ARGUMENT",
            name,
            "error_for_invalid_value_with_reason",
            describe_received_value(value),
            f"Expected a rank-{rank} Tensor {shape_description}",
        )
    actual_rank = value.ndim
    if actual_rank != rank:
        reject_input(
            "INVALID_ARGUMENT",
            name,
            "error_for_invalid_shape_with_reason",
            str(tuple(value.shape)),
            f"Expected a rank-{rank} Tensor {shape_description}",
        )


def describe_npu_format(value):
    code = int(value)
    name = {2: "ND", 29: "FRACTAL_NZ"}.get(code)
    return f"{name} ({code})" if name is not None else f"NPU format {code}"


def validate_tensor(name, value, shape, dtype, device, *, nz=False, cache_axis0=False):
    if not isinstance(value, torch.Tensor):
        reject_input(
            "INVALID_TYPE",
            name,
            "error_for_invalid_value_with_reason",
            describe_received_value(value),
            f"Expected a Tensor of shape {tuple(shape)} with dtype {dtype}",
        )
    actual_shape = tuple(value.shape)
    if actual_shape != tuple(shape):
        reject_input(
            "INVALID_ARGUMENT",
            name,
            "error_for_invalid_shape",
            str(actual_shape),
            str(tuple(shape)),
        )
    if value.dtype != dtype:
        reject_input(
            "INVALID_TYPE",
            name,
            "error_for_invalid_dtype",
            str(value.dtype),
            str(dtype),
        )
    if value.device != device:
        raise _make_validation_exception(
            "INVALID_ARGUMENT",
            f"{name} is on {value.device}. Move it to the same device as x ({device})",
        )
    if cache_axis0:
        width = shape[-1]
        strides = value.stride()
        expected_inner_strides = (width, width, 1)
        if tuple(strides[1:]) != expected_inner_strides:
            reject_input(
                "INVALID_ARGUMENT",
                name,
                "error_for_invalid_stride",
                str(tuple(strides[1:])),
                str(expected_inner_strides),
            )
        minimum_stride = shape[1] * width
        if strides[0] < minimum_stride:
            reject_input(
                "INVALID_ARGUMENT",
                name,
                "error_for_invalid_stride",
                str(strides[0]),
                f"at least {minimum_stride} for shape {tuple(shape)}",
            )
    else:
        if not value.is_contiguous():
            reject_input(
                "INVALID_ARGUMENT",
                name,
                "error_for_invalid_stride",
                str(value.stride()),
                "contiguous strides",
            )
    fmt = torch_npu.get_npu_format(value)
    allowed_formats = (29,) if nz else (0, 2)
    if fmt not in allowed_formats:
        expected_format = "FRACTAL_NZ (29)" if nz else "ND"
        reject_input(
            "INVALID_ARGUMENT",
            name,
            "error_for_invalid_format",
            describe_npu_format(fmt),
            expected_format,
        )


def validate_attributes(attributes):
    norm_eps = attributes.norm_eps
    qkv_quant_mode = attributes.qkv_quant_mode
    cache_mode = attributes.cache_mode
    qr_scale = attributes.qr_scale
    kvr_scale = attributes.kvr_scale
    rope_mode = attributes.rope_mode
    return_qr = attributes.return_qr
    for name, value, enum_type, allowed in (
        ("qkv_quant_mode", qkv_quant_mode, QkvQuantMode, _QKV_QUANT_MODE_VALUES),
        ("rope_mode", rope_mode, RopeMode, _ROPE_MODE_VALUES),
    ):
        if type(value) is not int:
            reject_input(
                "INVALID_TYPE",
                name,
                "error_with_invalid_attr",
                describe_received_value(value),
                f"an integer from {_mode_options(enum_type)}",
            )
        if value not in allowed:
            expected = _mode_options(enum_type)
            reject_input(
                "INVALID_ARGUMENT",
                name,
                "error_with_invalid_attr",
                _dfx_text(value),
                expected,
            )
    if not isinstance(cache_mode, CacheMode):
        reject_input(
            "INVALID_TYPE",
            "cache_mode",
            "error_with_invalid_attr",
            describe_received_value(cache_mode),
            f"a CacheMode enum from {_mode_options(CacheMode)}",
        )
    validate_return_qr(return_qr)
    validate_scalar_types(norm_eps, qr_scale, kvr_scale)
    norm_eps_expected = "Expected a finite FP32 value greater than 0"
    scale_expected = (
        "Expected a finite FP32 value. Zero and negative values are allowed. "
        "NaN and infinity are invalid"
    )
    for name, value in (
        ("norm_eps", norm_eps),
        ("qr_scale", qr_scale),
        ("kvr_scale", kvr_scale),
    ):
        try:
            scalar_value = float(value)
            fp32_value = struct.unpack("f", struct.pack("f", scalar_value))[0]
        except OverflowError as error:
            raise host_validation_error(
                "INVALID_ARGUMENT",
                parameter=name,
                diagnostic=(
                    "error_for_invalid_value_with_reason",
                    _dfx_text(value),
                    norm_eps_expected if name == "norm_eps" else scale_expected,
                ),
            ) from error
        if not math.isfinite(scalar_value):
            reject_input(
                "INVALID_ARGUMENT",
                name,
                "error_for_invalid_value_with_reason",
                repr(value),
                norm_eps_expected if name == "norm_eps" else scale_expected,
            )
        if not math.isfinite(fp32_value):
            reject_input(
                "INVALID_ARGUMENT",
                name,
                "error_for_invalid_value_with_reason",
                repr(value),
                norm_eps_expected if name == "norm_eps" else scale_expected,
            )
        if name == "norm_eps" and fp32_value <= 0:
            reject_input(
                "INVALID_ARGUMENT",
                name,
                "error_for_invalid_value_with_reason",
                repr(value),
                f"{norm_eps_expected}. FP32 value after conversion is {fp32_value!r}",
            )
    grouped_kv_mode = QkvQuantMode.A16C8_KV_NOPE_FP8_E4M3_PER_TOKEN_GROUP_GROUP_SIZE_128_ROPE_BF16_SCALE_FLOAT_KV_CACHE_LAYOUT_N_NOPE_ROPE_SCALE
    if qkv_quant_mode == grouped_kv_mode.value and cache_mode == CacheMode.PA_NZ:
        reject_input(
            "INVALID_ARGUMENT",
            "qkv_quant_mode/cache_mode",
            "error_for_invalid_values_with_reason",
            f"qkv_quant_mode={_mode_label(grouped_kv_mode)}, cache_mode={_mode_label(cache_mode)}",
            f"The selected qkv_quant_mode requires cache_mode={_mode_label(CacheMode.PA_BSND)}",
        )


class _ProjectionDimensions(NamedTuple):
    tokens: int
    dim: int
    q_lora: int
    heads: int
    nope_dim: int
    rope_dim: int
    nz: bool


def validate_projection_dimensions(inputs, rope_mode):
    x, wqa, wqb, wkva, wkb = inputs.x, inputs.wqa, inputs.wqb, inputs.wkva, inputs.wkb
    norm_weight_qa = inputs.norm_weight_qa
    require_rank("x", x, 2, "(T, dim)")
    if x.device.type != "npu":
        raise _make_validation_exception(
            "INVALID_ARGUMENT", f"x must be on an NPU, got device {x.device}"
        )
    (tokens, dim) = x.shape
    require_shape_size(
        1024 <= dim <= 8192 and dim % 256 == 0,
        "x.shape[1] (dim)",
        dim,
        "in [1024, 8192] and divisible by 256",
    )
    require_rank("norm_weight_qa", norm_weight_qa, 1, "(q_lora,)")
    q_lora = norm_weight_qa.shape[0]
    require_shape_size(
        q_lora in Q_LORA_VALUES,
        "norm_weight_qa.shape[0] (q_lora)",
        q_lora,
        "one of 640, 1024, 1536, 2048",
    )
    require_rank("wkb", wkb, 3, "(N, Dn, 512)")
    (heads, nope_dim, kv_lora) = wkb.shape
    require_shape_size(
        1 <= heads <= 128,
        "wkb.shape[0] (N)",
        heads,
        "in [1, 128]",
    )
    require_shape_size(
        kv_lora == KV_LORA,
        "wkb.shape[2] (kv_lora)",
        kv_lora,
        "512",
    )
    for name, weight, nd_shape, nz_shape in (
        ("wqa", wqa, "(q_lora, dim)", "(dim, q_lora)"),
        ("wqb", wqb, "(N * (Dn + Dr), q_lora)", "(q_lora, N * (Dn + Dr))"),
        ("wkva", wkva, "(512 + Dr, dim)", "(dim, 512 + Dr)"),
    ):
        require_rank(
            name,
            weight,
            2,
            f"with logical shape {nd_shape} in ND (format 2) "
            f"or {nz_shape} in FRACTAL_NZ (format 29)",
        )
        if weight.device != x.device:
            raise _make_validation_exception(
                "INVALID_ARGUMENT",
                f"{name} is on {weight.device}. Move it to the same device as x ({x.device})",
            )
    formats = tuple(torch_npu.get_npu_format(weight) for weight in (wqa, wqb, wkva))
    if formats not in ((2, 2, 2), (29, 29, 29)):
        actual_formats = ", ".join(
            f"{name}={describe_npu_format(fmt)}"
            for name, fmt in zip(("wqa", "wqb", "wkva"), formats)
        )
        reject_input(
            "INVALID_ARGUMENT",
            "wqa/wqb/wkva",
            "error_for_invalid_formats_with_reason",
            actual_formats,
            "all three weights must use ND (2) or all use FRACTAL_NZ (29)",
        )
    nz = formats[0] == 29
    rope_dim = wkva.shape[1 if nz else 0] - KV_LORA
    if (nope_dim, rope_dim) not in ((128, 64), (192, 64), (256, 0)):
        reject_input(
            "INVALID_ARGUMENT",
            "wkb/wkva (Dn, Dr)",
            "error_for_invalid_shapesizes_with_reason",
            str((nope_dim, rope_dim)),
            "Supported (Dn, Dr) pairs are (128, 64), (192, 64), and (256, 0)",
        )
    if rope_dim == 0 and rope_mode != RopeMode.NO_ROPE.value:
        reject_input(
            "INVALID_ARGUMENT",
            "rope_mode",
            "error_with_invalid_attr",
            _mode_label(RopeMode(rope_mode)),
            f"{_mode_label(RopeMode.NO_ROPE)} when Dr=0",
        )
    return _ProjectionDimensions(tokens, dim, q_lora, heads, nope_dim, rope_dim, nz)


def validate_projection_tensors(
    inputs, tokens, dim, q_lora, heads, nope_dim, rope_dim, nz
):
    x, wqa, wqb, wkva, wkb = inputs.x, inputs.wqa, inputs.wqb, inputs.wkva, inputs.wkb
    norm_weight_qa, norm_weight_kva = inputs.norm_weight_qa, inputs.norm_weight_kva
    device = x.device
    validate_tensor("x", x, (tokens, dim), torch.bfloat16, device)
    for name, weight, shape in (
        ("wqa", wqa, (q_lora, dim)),
        ("wqb", wqb, (heads * (nope_dim + rope_dim), q_lora)),
        ("wkva", wkva, (KV_LORA + rope_dim, dim)),
    ):
        validate_tensor(
            name, weight, shape[::-1] if nz else shape, torch.bfloat16, device, nz=nz
        )
        if nz:
            if weight._is_view() or weight.storage_offset() != 0:
                reject_input(
                    "INVALID_ARGUMENT",
                    name,
                    "error_for_invalid_value_with_reason",
                    "NZ storage view or nonzero offset",
                    "Pass the original FRACTAL_NZ allocation with storage_offset=0",
                )
            if tokens == 0:
                # Empty calls skip DSL storage preflight. All supported BF16 weight axes are 16-aligned.
                elements = weight.numel()
                storage = weight.untyped_storage()
                pointer = weight.data_ptr()
                invalid_size = (
                    torch_npu.get_storage_size(weight) != elements
                    or storage.nbytes() < elements * weight.element_size()
                )
                if invalid_size or pointer == 0 or pointer != storage.data_ptr():
                    reject_input(
                        "INVALID_ARGUMENT",
                        name,
                        "error_for_invalid_value_with_reason",
                        "incompatible FRACTAL_NZ allocation",
                        "Expected the root pointer and physical storage for the complete BF16 NZ weight",
                    )
    validate_tensor("wkb", wkb, (heads, nope_dim, KV_LORA), torch.bfloat16, device)
    validate_tensor("norm_weight_qa", norm_weight_qa, (q_lora,), torch.float32, device)
    validate_tensor(
        "norm_weight_kva", norm_weight_kva, (KV_LORA,), torch.float32, device
    )


def validate_cache_tensors(inputs, tokens, rope_dim, qkv_quant_mode):
    kv_cache, cache_index, quant_scale_kv = (
        inputs.kv_cache,
        inputs.cache_index,
        inputs.quant_scale_kv,
    )
    device = inputs.x.device
    require_rank("kv_cache", kv_cache, 4, "(block_number, block_size, 1, Dtile)")
    (blocks, block_size, cache_heads, _) = kv_cache.shape
    require_shape_size(
        blocks > 0,
        "kv_cache.shape[0] (block_number)",
        blocks,
        "positive",
    )
    require_shape_size(
        16 <= block_size <= 1024 and block_size % 16 == 0,
        "kv_cache.shape[1] (block_size)",
        block_size,
        "in [16, 1024] and divisible by 16",
    )
    require_shape_size(
        cache_heads == 1,
        "kv_cache.shape[2] (Nkv)",
        cache_heads,
        "1",
    )
    expected_width = dtile_for(rope_dim) if qkv_quant_mode == 1 else KV_LORA + rope_dim
    cache_dtype = (
        torch.bfloat16
        if qkv_quant_mode == 0
        else torch.uint8
        if qkv_quant_mode == 3
        else torch.float8_e4m3fn
    )
    validate_tensor(
        "kv_cache",
        kv_cache,
        (blocks, block_size, 1, expected_width),
        cache_dtype,
        device,
        cache_axis0=True,
    )
    validate_tensor("cache_index", cache_index, (tokens,), torch.int64, device)
    if qkv_quant_mode in (2, 3):
        if quant_scale_kv is None:
            reject_input(
                "INVALID_TYPE",
                "quant_scale_kv",
                "error_for_invalid_value_with_reason",
                "None",
                f"Expected a torch.float32 Tensor of shape (1,) containing a finite scale "
                f"when qkv_quant_mode is {_mode_label(QkvQuantMode(qkv_quant_mode))}",
            )
        validate_tensor("quant_scale_kv", quant_scale_kv, (1,), torch.float32, device)
    elif quant_scale_kv is not None:
        reject_input(
            "INVALID_ARGUMENT",
            "quant_scale_kv",
            "error_for_invalid_value_with_reason",
            describe_received_value(quant_scale_kv),
            f"Expected None when qkv_quant_mode is {_mode_label(QkvQuantMode(qkv_quant_mode))}",
        )


def validate_rope_tensors(inputs, tokens, rope_dim, rope_mode):
    rope_sin, rope_cos = inputs.rope_sin, inputs.rope_cos
    device = inputs.x.device
    if rope_dim and rope_mode:
        validate_tensor(
            "rope_sin", rope_sin, (tokens, rope_dim), torch.bfloat16, device
        )
        validate_tensor(
            "rope_cos", rope_cos, (tokens, rope_dim), torch.bfloat16, device
        )
    else:
        if (rope_sin is None) != (rope_cos is None):
            reject_input(
                "INVALID_ARGUMENT",
                "rope_sin/rope_cos",
                "error_for_invalid_values_with_reason",
                f"rope_sin={describe_received_value(rope_sin)}, rope_cos={describe_received_value(rope_cos)}",
                f"Expected two BF16 tensors of shape {(tokens, rope_dim)} or None for both",
            )
        if rope_sin is not None:
            validate_tensor(
                "rope_sin", rope_sin, (tokens, rope_dim), torch.bfloat16, device
            )
            validate_tensor(
                "rope_cos", rope_cos, (tokens, rope_dim), torch.bfloat16, device
            )


def validate(inputs, attributes):
    validate_attributes(attributes)
    rope_mode = attributes.rope_mode
    qkv_quant_mode = attributes.qkv_quant_mode
    return_qr = attributes.return_qr
    tokens, dim, q_lora, heads, nope_dim, rope_dim, nz = validate_projection_dimensions(
        inputs,
        rope_mode,
    )
    validate_projection_tensors(
        inputs, tokens, dim, q_lora, heads, nope_dim, rope_dim, nz
    )
    validate_cache_tensors(inputs, tokens, rope_dim, qkv_quant_mode)
    validate_rope_tensors(inputs, tokens, rope_dim, rope_mode)
    return _Metadata(
        tokens=int(tokens),
        dim=int(dim),
        q_lora=int(q_lora),
        rows_qb=int(heads * (nope_dim + rope_dim)),
        kvr=int(KV_LORA + rope_dim),
        heads=int(heads),
        nope_dim=int(nope_dim),
        rope_dim=int(rope_dim),
        weight_format="nz" if nz else "nd",
        qkv_quant_mode=int(qkv_quant_mode),
        rope_active=bool(rope_dim and rope_mode),
        return_qr=return_qr,
    )


def validate_schema_modes(qkv_quant_mode, cache_mode, rope_mode):
    for name, value, enum_type, allowed in (
        ("qkv_quant_mode", qkv_quant_mode, QkvQuantMode, _QKV_QUANT_MODE_VALUES),
        ("cache_mode", cache_mode, CacheMode, _CACHE_MODE_VALUES),
        ("rope_mode", rope_mode, RopeMode, _ROPE_MODE_VALUES),
    ):
        if type(value) is not int:
            actual = describe_received_value(value)
            expected = _mode_options(enum_type)
            reject_input(
                "INVALID_TYPE",
                name,
                "error_with_invalid_attr",
                actual,
                f"integer from {expected}",
            )
        if value not in allowed:
            expected = _mode_options(enum_type)
            reject_input(
                "INVALID_ARGUMENT",
                name,
                "error_with_invalid_attr",
                _dfx_text(value),
                expected,
            )


def _ceil_align(value, alignment):
    return (value + alignment - 1) // alignment * alignment


@lru_cache(maxsize=1)
def _device_arch(device):
    name = torch.npu.get_device_properties(device).name.upper()
    _require(
        name.startswith("ASCEND960"),
        f"mla_prolog_v4 arch92 requires an Ascend960 device, got {name!r}",
    )
    # Refresh the process-wide hardware counts once when the selected card changes.
    info = cannbotdsl.get_platform_info(force_refresh=True)
    _require(info.available, f"cannot query the architecture of {device}")
    return info.npu_arch


def _core_num(x):
    expected = _device_arch(x.device)
    stream = torch.npu.current_stream(x.device)
    info = cannbotdsl.get_platform_info(stream=stream)
    if not info.available or info.npu_arch != expected:
        # The DSL caches one hardware snapshot across devices. Keep the stream quota.
        info = cannbotdsl.get_platform_info(force_refresh=True, stream=stream)
    _require(
        info.npu_arch in ("dav-9201", "dav-9202"),
        f"mla_prolog_v4 arch92 requires an Ascend960 execution stream, got {info.npu_arch!r}",
    )
    _require(
        info.available and info.cube_core_num > 0 and info.vector_core_num > 0,
        "current stream has no valid MIX-core capacity",
    )
    return min(int(info.cube_core_num), int(info.vector_core_num))


def _empty_outputs(meta, device):
    q_dtype = (
        torch.bfloat16
        if meta.qkv_quant_mode < 2
        else torch.float8_e4m3fn
        if meta.qkv_quant_mode == 2
        else torch.uint8
    )
    q = torch.empty((meta.tokens, meta.heads, meta.kvr), dtype=q_dtype, device=device)
    if meta.qkv_quant_mode < 2 or (meta.tokens == 0 and meta.qkv_quant_mode == 3):
        descale = torch.empty((0,), dtype=torch.float32, device=device)
    elif meta.qkv_quant_mode == 2:
        descale = torch.empty(
            (meta.tokens, meta.heads, 1), dtype=torch.float32, device=device
        )
    else:
        descale = torch.empty((1,), dtype=torch.float32, device=device)
    qr_shape = (meta.tokens, meta.q_lora) if meta.return_qr else (0,)
    qr = torch.empty(qr_shape, dtype=torch.bfloat16, device=device)
    return (q, descale, qr)


def _select_schedule(meta, core_num):
    profile = token_profile(meta.tokens)
    shape_key = (
        (meta.dim, meta.q_lora, meta.kvr, meta.heads, meta.nope_dim)
        if meta.weight_format == "nz"
        else ()
    )
    key = _SchedulePlan(
        meta.weight_format,
        meta.qkv_quant_mode,
        meta.rope_active,
        meta.return_qr,
        profile,
        shape_key,
    )
    # Fuse the per-head work when heads can occupy at least three quarters of the MIX pairs.
    if 4 * meta.heads >= 3 * core_num and meta.nope_dim in _fused_nope_options(key):
        key = replace(key, fused_nope=meta.nope_dim)
    if (
        profile == PREFILL_ROWS
        and meta.tokens <= COMPACT_HEAD_ROWS
        and _compact_head_b0_allowed(key)
    ):
        key = replace(key, profile=COMPACT_HEAD_ROWS)
    step_batch = min(meta.tokens, PREFILL_ROWS)
    # For a returned BF16 QR, reduce cancellation in long NZ accumulations.
    # Keep the existing NZ plan if filling the partial buffer would require
    # a sub-K128 tile or still exceed the QR accumulation budget.
    max_qa_parts = FRONT_PARTIAL_BYTES // (meta.q_lora * ITEM_F32)
    short_nz_qr = (
        key.fmt == "nz"
        and core_num == 64
        and meta.qkv_quant_mode == 0
        and meta.dim % (max_qa_parts * CUBE_BK) == 0
        and meta.dim <= max_qa_parts * QR_MAX_PARTIAL_K
    )
    qa_max_k = (
        QR_MAX_PARTIAL_K
        if (key.fmt == "nd" or short_nz_qr)
        and meta.return_qr
        and step_batch == PREFILL_ROWS
        else None
    )
    # A single large HiF8 head batch shares one peak. Bound the QA
    # accumulation before the peak is taken, leaving small heads alone.
    if (
        key.fmt == "nz"
        and meta.qkv_quant_mode == 3
        and core_num == 64
        and meta.tokens <= 8
        and meta.heads >= core_num
    ):
        qa_max_k = QR_MAX_PARTIAL_K
    # Mode 1 exposes KR directly as BF16. Avoid sub-panel KVA splits for
    # prefill: the extra FP32 partial merges amplify cancellation before RoPE.
    kva_min_k = (
        NZ_PANEL_K
        if meta.qkv_quant_mode == 1 and meta.rope_active and step_batch == PREFILL_ROWS
        else None
    )
    # Near cancellation, long FP32 accumulations can move CKV across a HiF8
    # rounding boundary. Limit each partial to one K panel when all K256 x N128
    # tiles of the CKV-only projection fit in one wave.
    kva_max_k = None
    if meta.qkv_quant_mode == 3 and meta.kvr == KV_LORA and step_batch == PREFILL_ROWS:
        panel_tasks = (meta.dim // NZ_PANEL_K) * (meta.kvr // FRONT_BASE_N)
        if panel_tasks <= core_num:
            kva_max_k = NZ_PANEL_K
    (qa_parts, qa_single_n), (kva_parts, kva_single_n) = _front_plan(
        meta.dim,
        meta.q_lora,
        meta.kvr,
        step_batch,
        core_num,
        qa_max_partial_k=qa_max_k,
        kva_min_partial_k=kva_min_k,
        kva_max_partial_k=kva_max_k,
    )
    # Allow one wave of short, equal K groups when a returned QR would
    # otherwise be built from long FP32 accumulations. The wide reader
    # merges at most 64 groups with TwoSum, one N stripe at a time.
    panels = meta.dim // NZ_PANEL_K
    row_bytes = panels * meta.q_lora * ITEM_F32
    if (
        key.fmt == "nd"
        and core_num == 64
        and meta.qkv_quant_mode == 2
        and qa_max_k is not None
        and meta.dim > qa_parts * qa_max_k
        and meta.dim % NZ_PANEL_K == 0
        and meta.q_lora % (2 * CUBE_BN) == 0
        and 3 * core_num <= 8 * panels <= 4 * core_num
        and FRONT_PARTIAL_BYTES < row_bytes <= QA_WIDE_PARTIAL_BYTES
    ):
        if meta.dim % (core_num * 32) == 0:
            qa_parts, qa_single_n = core_num, meta.q_lora
        else:
            qa_parts, qa_single_n = panels, meta.q_lora // 2
    elif (
        core_num == 64
        and step_batch == PREFILL_ROWS
        and key.fmt == "nz"
        and meta.return_qr
        and meta.q_lora == Q_LORA_MAX
    ):
        if (
            meta.qkv_quant_mode == 2
            and meta.kvr == KV_LORA
            and meta.dim > qa_parts * QR_MAX_PARTIAL_K
            and meta.dim <= core_num * CUBE_BK
        ):
            qa_parts, qa_single_n = meta.dim // CUBE_BK, meta.q_lora
        elif short_nz_qr and meta.dim > max_qa_parts * NZ_PANEL_K:
            qa_parts = 2 * max_qa_parts
            qa_single_n = meta.q_lora // (core_num // qa_parts)
    # Limit cancellation before a large gamma amplifies the returned QR.
    # Keep a complete K64 group per Cube task on short NZ projections.
    if (
        core_num == 64
        and step_batch == PREFILL_ROWS
        and key.fmt == "nz"
        and meta.qkv_quant_mode == 1
        and meta.return_qr
        and meta.rope_active
        and not key.fused_nope
        and meta.q_lora == 2 * KV_LORA
        and max_qa_parts * 64 < meta.dim <= 2 * meta.q_lora
    ):
        qa_parts = meta.dim // 64
    key = replace(
        key,
        front_split=(qa_parts > 1, kva_parts > 1),
        front_widths=(_front_tile_width(qa_single_n), _front_tile_width(kva_single_n)),
    )
    staged_nz = key.fmt == "nz" and key.qkv_quant_mode == 0 and not key.fused_nope
    if staged_nz and 0 < key.profile <= QB_WIDE_PANEL_MAX_ROWS:
        key = replace(
            key, qb_columns=_select_qb_columns(meta.rows_qb, meta.heads, core_num)
        )
    key = replace(key, window_rows=_select_window_rows(meta, key, core_num))
    key = replace(
        key,
        wkb_columns=_select_wkb_columns(meta, core_num, key),
        qa_reuse_a=_select_qa_reuse_a(key, qa_parts, qa_single_n, core_num),
        qb_reuse_a=core_num == 64 and _can_reuse_qb(key),
    )
    if key.qa_reuse_a and key.profile == COMPACT_HEAD_ROWS:
        qa_parts *= 2
        split_kva = kva_parts > 1 and meta.dim == 7168
        if (
            split_kva
            and meta.kvr == KV_LORA + ROPE_DIM_MAX
            and key.front_widths[1] == BKW
        ):
            kva_parts = KVA_PAIR_PARTS
    return key, qa_parts, qa_single_n, kva_parts, kva_single_n


def _launch(meta, inputs, attributes):
    device = inputs.x.device
    if device.index is None or device.index == torch.npu.current_device():
        return _launch_on_device(meta, inputs, attributes)
    with torch.npu.device(device):
        return _launch_on_device(meta, inputs, attributes)


def _launch_on_device(meta, inputs, attributes):
    x = inputs.x
    mode = meta.qkv_quant_mode
    core_num = _core_num(x)
    plan, qa_parts, qa_single_n, kva_parts, kva_single_n = _select_schedule(
        meta, core_num
    )
    nz = meta.weight_format == "nz"
    program = get_program(_compile_key(meta, plan))
    rows = (
        plan.window_rows
        if plan.profile == GENERIC_PROFILE
        else (PREFILL_ROWS if plan.profile == COMPACT_HEAD_ROWS else plan.profile)
    )
    is_tensor_quantized = meta.qkv_quant_mode in (2, 3)
    q, descale, qr = _empty_outputs(meta, x.device)
    ws_qa_raw = torch.empty(
        (rows * qa_parts, meta.q_lora),
        dtype=torch.float32 if qa_parts > 1 else torch.bfloat16,
        device=x.device,
    )
    ws_kva_raw = torch.empty(
        (rows * kva_parts, meta.kvr),
        dtype=torch.float32 if kva_parts > 1 else torch.bfloat16,
        device=x.device,
    )
    # Limit the replay path to long fused HiF8 calls with FP32 Q larger than L2.
    checkpoint = (
        mode == 3
        and plan.fused_nope != 0
        and meta.tokens >= HIF8_QB_CHECKPOINT_MIN_TOKENS
        and meta.tokens * meta.heads * meta.kvr * ITEM_F32 > L2_BYTES
    )
    if checkpoint:
        ws_q_proj = torch.empty(
            (meta.tokens, meta.rows_qb), dtype=torch.bfloat16, device=x.device
        )
    elif plan.fused_nope:
        ws_q_proj = q.new_empty((0, meta.rows_qb), dtype=torch.bfloat16)
    else:
        ws_q_proj = torch.empty(
            (rows, meta.rows_qb), dtype=torch.bfloat16, device=x.device
        )
    if is_tensor_quantized:
        fp_rows = min(meta.tokens, rows) if mode == 2 else meta.tokens
        if (plan.fused_nope and mode == 2) or checkpoint:
            fp_rows = 0
        ws_q_fp = torch.empty(
            (fp_rows, meta.heads, meta.kvr), dtype=torch.float32, device=x.device
        )
    if mode == 3:
        amax_slots = _ceil_align(core_num, AMAX_VECTOR_LANES)
        if checkpoint:
            amax_slots += AMAX_VECTOR_LANES
        ws_amax = torch.empty((amax_slots,), dtype=torch.float32, device=x.device)
    if qa_parts == 1:
        ws_qb_aux = ws_qa_raw
    elif meta.return_qr and meta.tokens >= rows:
        ws_qb_aux = qr[:rows]
    else:
        ws_qb_aux = torch.empty(
            (rows, meta.q_lora), dtype=torch.bfloat16, device=x.device
        )

    rope_sin, rope_cos = inputs.rope_sin, inputs.rope_cos
    if not meta.rope_active:
        rope_sin = rope_cos = qr.as_strided((0, ROPE_DIM_MAX), (ROPE_DIM_MAX, 1))
    qb_columns = (
        plan.qb_columns or nz_qb_tile_width(meta.rows_qb, meta.heads, mode)
        if nz and not plan.fused_nope
        else 0
    )
    bm = (
        PREFILL_ROWS
        if plan.profile in (GENERIC_PROFILE, COMPACT_HEAD_ROWS)
        else plan.profile
    )
    qa_load_hint = (
        L2_LOAD_NOTALLOC_KEEP
        if nz and bm <= 8 and mode == 0 and meta.heads >= WKB_STREAM_MIN_HEADS
        else 0
    )
    qb_load_hint = 0
    if 8 < bm <= 64 and mode == 0 and meta.heads >= 96:
        qb_load_hint = L2_LOAD_NOTALLOC_KEEP
    elif bm <= QB_WIDE_PANEL_MAX_ROWS and meta.heads == 64:
        qb_load_hint = L2_LOAD_PERSISTENT
    wkb_load_hint = (
        L2_LOAD_NOTALLOC_KEEP
        if (bm <= 8 or (nz and mode != 2 and bm <= 64)) and meta.heads >= 96
        else 0
    )
    launch_values = {
        "x": x,
        "wqa": inputs.wqa,
        "wqb": inputs.wqb,
        "wkva": inputs.wkva,
        "wkb": inputs.wkb,
        "norm_weight_qa": inputs.norm_weight_qa.view(1, -1),
        "norm_weight_kva": inputs.norm_weight_kva.view(1, -1),
        "kv_cache": inputs.kv_cache,
        "cache_index": inputs.cache_index,
        "quant_scale_kv": inputs.quant_scale_kv,
        "rope_sin": rope_sin,
        "rope_cos": rope_cos,
        "q": q,
        "descale_q": descale,
        "qr": qr.view(-1, meta.q_lora),
        "ws_qa_raw": ws_qa_raw
        if qa_parts == 1
        else ws_qa_raw.new_empty((0, meta.q_lora), dtype=torch.bfloat16),
        "ws_qa_fp32": ws_qa_raw
        if qa_parts > 1
        else ws_qa_raw.new_empty((0, meta.q_lora), dtype=torch.float32),
        "ws_kva_raw": ws_kva_raw
        if kva_parts == 1
        else ws_kva_raw.new_empty((0, meta.kvr), dtype=torch.bfloat16),
        "ws_kva_fp32": ws_kva_raw
        if kva_parts > 1
        else ws_kva_raw.new_empty((0, meta.kvr), dtype=torch.float32),
        "ws_q_proj": ws_q_proj,
        "ws_qb_aux": ws_qb_aux,
        "norm_eps": float(attributes.norm_eps),
        "qr_scale": float(attributes.qr_scale),
        "kvr_scale": float(attributes.kvr_scale),
        "cache_mode": int(attributes.cache_mode == CacheMode.PA_NZ),
        "rope_mode": attributes.rope_mode,
        "profile": plan.profile,
        "window_rows": plan.window_rows,
        "qa_width": plan.front_widths[0],
        "kva_width": plan.front_widths[1],
        "qa_single_n": qa_single_n,
        "kva_single_n": kva_single_n,
        "qb_columns": qb_columns,
        "wkb_columns": plan.wkb_columns,
        "fused_nope": plan.fused_nope,
        "qa_reuse_a": int(plan.qa_reuse_a),
        "qb_reuse_a": int(plan.qb_reuse_a),
        "qa_load_hint": qa_load_hint,
        "qb_load_hint": qb_load_hint,
        "wkb_load_hint": wkb_load_hint,
        "core_num": core_num,
    }
    if is_tensor_quantized:
        launch_values["ws_q_fp"] = ws_q_fp
    else:
        # Validated BF16 NZ weights are root allocations with both axes 16-aligned.
        # The KR boundary also locates the preceding CKV planes. Without RoPE
        # only CKV uses this address, after subtracting the entire CKV span.
        launch_values["kr_address"] = (
            inputs.wkva.data_ptr() + KV_LORA * meta.dim * ITEM_A16
            if nz and (meta.rope_active or (mode == 0 and core_num == 64))
            else 0
        )
    if mode == 3:
        launch_values["ws_amax"] = ws_amax
        launch_values["qa_address"] = (
            inputs.wqa.data_ptr() if nz and core_num == 64 and bm <= 8 else 0
        )
    program(*(launch_values[field.name] for field in _HOST_FIELDS[mode]))
    return q, descale, qr


# Direct Python entry: fixed (q, descale_q, qr) slots; kv_cache is mutated in place.
def mla_prolog_v2_native(
    x: torch.Tensor,
    wqa: torch.Tensor,
    wqb: torch.Tensor,
    wkva: torch.Tensor,
    wkb: torch.Tensor,
    norm_weight_qa: torch.Tensor,
    norm_weight_kva: torch.Tensor,
    kv_cache: torch.Tensor,
    cache_index: torch.Tensor,
    qkv_quant_mode: QkvQuantMode,
    *,
    quant_scale_kv: Optional[torch.Tensor] = None,
    rope_sin: Optional[torch.Tensor] = None,
    rope_cos: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-5,
    cache_mode: CacheMode = CacheMode.PA_BSND,
    qr_scale: float = 1.0,
    kvr_scale: float = 1.0,
    rope_mode: RopeMode = RopeMode.ROPE_INTERLEAVE_HALF,
    return_qr: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute MLA Prolog and update kv_cache in place.

    Args:
        x: BF16 ND input, (T, dim).
        wqa: BF16 weight, ND (q_lora, dim), NZ (dim, q_lora).
        wqb: BF16 weight, ND (N*(Dn+Dr), q_lora), NZ (q_lora, N*(Dn+Dr)).
        wkva: BF16 weight, ND (512+Dr, dim), NZ (dim, 512+Dr).
            wqa/wqb/wkva must be all ND or all true NZ. For a BF16 weight with
            input dimension K and output dimension N, its NZ storage is
            (N // 16, K // 16, 16, 16).
        wkb: BF16 ND weight, (N, Dn, 512).
        norm_weight_qa: FP32 gamma, (q_lora,).
        norm_weight_kva: FP32 gamma, (512,).
        kv_cache: Mutable Cache; layout selected by cache_mode.
        cache_index: INT64 indices, (T,); negative indices skip Cache writes.
        quant_scale_kv: FP32 (1,), required for modes 2 and 3.
        rope_sin: BF16 (T, Dr), paired with rope_cos when RoPE is enabled.
        rope_cos: BF16 (T, Dr), paired with rope_sin.
        norm_eps: Shared positive FP32-representable RMSNorm epsilon.
        qkv_quant_mode: 0 for BF16, 1 for grouped FP8 KV (PA_BSND only),
            2 for FP8 Q/KV (Q scale per token and head), or 3 for HiF8 Q/KV (global Q scale).
        cache_mode: PA_BSND or PA_NZ physical Cache addressing.
        qr_scale: Scales QA RMSNorm output before the BF16 CQ cast.
        kvr_scale: Scales normalized Ckv only, never KR.
        rope_mode: NO_ROPE, ROPE_INTERLEAVE_HALF or ROPE_HALF; Dr=0 requires NO_ROPE.
        return_qr: Whether the fixed qr slot contains the BF16 CQ.

    Returns:
        (q, descale_q, qr). Disabled descale_q/qr slots have shape (0,).
        HiF8 q/Cache use uint8 raw-byte carriers, not UINT8 quantization.
        T=0 returns empty outputs without a Kernel launch; Cache is unchanged.
        Empty descale_q is (0, N, 1) in A8C8_Q_FP8_E4M3_PER_TOKEN_HEAD_KV_FP8_E4M3_PER_TENSOR and (0,) in other modes.
        No Cache clone, copy-back or extra Cache output is introduced.
    """
    validate_mode_enums(qkv_quant_mode, cache_mode, rope_mode)
    inputs = _InputTensors(
        x=x,
        wqa=wqa,
        wqb=wqb,
        wkva=wkva,
        wkb=wkb,
        norm_weight_qa=norm_weight_qa,
        norm_weight_kva=norm_weight_kva,
        kv_cache=kv_cache,
        cache_index=cache_index,
        quant_scale_kv=quant_scale_kv,
        rope_sin=rope_sin,
        rope_cos=rope_cos,
    )
    attributes = _Attributes(
        norm_eps=norm_eps,
        qkv_quant_mode=qkv_quant_mode.value,
        cache_mode=cache_mode,
        qr_scale=qr_scale,
        kvr_scale=kvr_scale,
        rope_mode=rope_mode.value,
        return_qr=return_qr,
    )
    meta = validate(inputs, attributes)
    if meta.tokens == 0:
        return _empty_outputs(meta, x.device)
    return _launch(meta, inputs, attributes)


# One device entry per Program. Keep the common decode and prefill schedules
# independent of test assets. Other schedules compile on demand in prefer mode.
_NATIVE_PROFILES = (
    # BF16 NZ, including case-k_low_time (M8) and case-k_top (M80).
    CompileKey("nz", 0, 1536, 1),
    CompileKey("nz", 0, 1536, 8),
    CompileKey("nz", 0, 1536, 32),
    CompileKey("nz", 0, 1536, 64),
    CompileKey("nz", 0, 1536, COMPACT_HEAD_ROWS),
    CompileKey("nz", 0, 1536, PREFILL_ROWS),
    CompileKey("nz", 0, 1536, GENERIC_PROFILE),
    CompileKey("nz", 0, 640, 8),
    CompileKey("nz", 0, 2048, 8),
    CompileKey("nz", 0, 2048, PREFILL_ROWS),
    # NZ with quantized cache. The staged FP8 prefill covers both 64-column tail layouts.
    CompileKey("nz", 1, 1536, 8),
    CompileKey("nz", 1, 1536, GENERIC_PROFILE),
    CompileKey("nz", 2, 1536, 8, 0),
    CompileKey("nz", 2, 1536, 8, 256),
    CompileKey("nz", 2, 1536, GENERIC_PROFILE, 0),
    CompileKey("nz", 3, 1536, 8),
    CompileKey("nz", 3, 1536, GENERIC_PROFILE, 0),
    CompileKey("nz", 1, 1024, 8),
    CompileKey("nz", 1, 1024, GENERIC_PROFILE),
    CompileKey("nz", 3, 2048, 8),
    CompileKey("nz", 3, 2048, GENERIC_PROFILE, 0),
    # ND profiles cover all supported Ql values.
    CompileKey("nd", 0, 0, 8),
    CompileKey("nd", 0, 0, GENERIC_PROFILE),
    CompileKey("nd", 1, 0, GENERIC_PROFILE),
    CompileKey("nd", 2, 0, 16, 0),
    CompileKey("nd", 2, 0, 16, 256),
    CompileKey("nd", 2, 0, GENERIC_PROFILE, 0),
    CompileKey("nd", 3, 0, GENERIC_PROFILE, 0),
)


@compile_cache
def compile_export_variant(fmt, qkv_quant_mode, q_lora, profile, window_head_width):
    key = CompileKey(fmt, qkv_quant_mode, q_lora, profile, window_head_width)
    session = current_collection()
    if session is None:
        return build_program(key)
    compiled = []
    with observe_compilations(lambda artifact, source: compiled.append(artifact)):
        program = build_program(key)
    try:
        if len(compiled) != 1:
            raise RuntimeError("MLA export must compile exactly one Program")
        session.add_task_metadata(
            "mla_dispatch",
            dict(
                schema_version=1,
                compile_key=_native_dispatch_key(key),
                binary_key=compiled[0].binary_key,
                source_sha256=native_sha(Path(__file__)),
            ),
        )
    except BaseException:
        program.close()
        raise
    return program


@export("mla_prolog_v4")
def export_mla_prolog_v4():
    for key in _NATIVE_PROFILES:
        compile_export_variant(*key)


def _close_programs():
    for program in _NATIVE_PROGRAMS.values():
        if program is not None:
            program.close()
    _NATIVE_PROGRAMS.clear()
    compile_export_variant.cache_clear()


atexit.register(_close_programs)

# Torch schema: Tensor(a!) declares Cache mutation. Outputs do not alias Cache; no
# clone/copy-back is inserted here.
_LIBRARY = None
# Preserve bool through Torch dispatch for the shared input validators.
_TORCH_SCHEMA = (
    "mla_prolog_v2("
    "Tensor x, "
    "Tensor wqa, "
    "Tensor wqb, "
    "Tensor wkva, "
    "Tensor wkb, "
    "Tensor norm_weight_qa, "
    "Tensor norm_weight_kva, "
    "Tensor(a!) kv_cache, "
    "Tensor cache_index, Scalar qkv_quant_mode, *, "
    "Tensor? quant_scale_kv=None, "
    "Tensor? rope_sin=None, "
    "Tensor? rope_cos=None, "
    "Scalar norm_eps=1e-5, "
    "Scalar cache_mode=0, "
    "Scalar qr_scale=1.0, "
    "Scalar kvr_scale=1.0, "
    "Scalar rope_mode=1, "
    "bool return_qr=False) -> (Tensor, Tensor, Tensor)"
)


def validate_torch_inputs(
    x: torch.Tensor,
    wqa: torch.Tensor,
    wqb: torch.Tensor,
    wkva: torch.Tensor,
    wkb: torch.Tensor,
    norm_weight_qa: torch.Tensor,
    norm_weight_kva: torch.Tensor,
    kv_cache: torch.Tensor,
    cache_index: torch.Tensor,
    qkv_quant_mode: int,
    *,
    quant_scale_kv: Optional[torch.Tensor] = None,
    rope_sin: Optional[torch.Tensor] = None,
    rope_cos: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-5,
    cache_mode: int = 0,
    qr_scale: float = 1.0,
    kvr_scale: float = 1.0,
    rope_mode: int = 1,
    return_qr: bool = False,
):
    """Validate eager input metadata without reading device values."""
    validate_schema_modes(qkv_quant_mode, cache_mode, rope_mode)
    inputs = _InputTensors(
        x=x,
        wqa=wqa,
        wqb=wqb,
        wkva=wkva,
        wkb=wkb,
        norm_weight_qa=norm_weight_qa,
        norm_weight_kva=norm_weight_kva,
        kv_cache=kv_cache,
        cache_index=cache_index,
        quant_scale_kv=quant_scale_kv,
        rope_sin=rope_sin,
        rope_cos=rope_cos,
    )
    attributes = _Attributes(
        norm_eps=norm_eps,
        qkv_quant_mode=qkv_quant_mode,
        cache_mode=CacheMode(cache_mode),
        qr_scale=qr_scale,
        kvr_scale=kvr_scale,
        rope_mode=rope_mode,
        return_qr=return_qr,
    )

    meta = validate(inputs, attributes)
    return meta, inputs, attributes


def mla_prolog_v2_npu(*args, **attrs):
    meta, inputs, attributes = validate_torch_inputs(*args, **attrs)
    if meta.tokens == 0:
        return _empty_outputs(meta, inputs.x.device)
    return _launch(meta, inputs, attributes)


# The Native collector imports this as a package. Profiling tools can load this file directly.
if __package__:
    from .mla_prolog_v4_meta import make_fake_impl
else:
    from importlib.util import module_from_spec, spec_from_file_location

    _meta_spec = spec_from_file_location(
        "mla_prolog_v4_meta", Path(__file__).with_name("mla_prolog_v4_meta.py")
    )
    _meta_module = module_from_spec(_meta_spec)
    _meta_spec.loader.exec_module(_meta_module)
    make_fake_impl = _meta_module.make_fake_impl

mla_prolog_v2_fake = make_fake_impl(
    validate_schema_modes, validate_scalar_types, require_rank, host_validation_error
)


def mla_prolog_v2_graph_npu(
    x,
    wqa,
    wqb,
    wkva,
    wkb,
    norm_weight_qa,
    norm_weight_kva,
    kv_cache,
    cache_index,
    qkv_quant_mode,
    *,
    quant_scale_kv=None,
    rope_sin=None,
    rope_cos=None,
    norm_eps=1e-5,
    cache_mode=0,
    qr_scale=1.0,
    kvr_scale=1.0,
    rope_mode=1,
    return_qr=False,
):
    """Graph dispatch with caller-validated Cache indices and scale values."""
    validate_schema_modes(qkv_quant_mode, cache_mode, rope_mode)
    return mla_prolog_v2_native(
        x,
        wqa,
        wqb,
        wkva,
        wkb,
        norm_weight_qa,
        norm_weight_kva,
        kv_cache,
        cache_index,
        quant_scale_kv=quant_scale_kv,
        rope_sin=rope_sin,
        rope_cos=rope_cos,
        norm_eps=norm_eps,
        qkv_quant_mode=QkvQuantMode(qkv_quant_mode),
        cache_mode=CacheMode(cache_mode),
        qr_scale=qr_scale,
        kvr_scale=kvr_scale,
        rope_mode=RopeMode(rope_mode),
        return_qr=return_qr,
    )


def register_torch():
    global _LIBRARY
    schemas = (
        ("mla_prolog_v2", _TORCH_SCHEMA, mla_prolog_v2_npu),
        (
            "_mla_prolog_v2_graph",
            _TORCH_SCHEMA.replace("mla_prolog_v2(", "_mla_prolog_v2_graph(", 1),
            mla_prolog_v2_graph_npu,
        ),
    )
    existing = getattr(
        torch.ops.cannbot_dsl_mla_prolog_v4_arch92, "mla_prolog_v2", None
    )
    if existing is not None:
        for name, schema, _ in schemas:
            registered = getattr(torch.ops.cannbot_dsl_mla_prolog_v4_arch92, name, None)
            expected = torch._C.parse_schema(
                "cannbot_dsl_mla_prolog_v4_arch92::" + schema
            )
            if registered is None or str(registered.default._schema) != str(expected):
                raise RuntimeError(
                    "mla_prolog_v2 is already registered with another schema"
                )
        return
    # Native discovery reimports this file under a temporary module name. Keep the
    # first registration alive and do not register the same Torch schema twice.
    _LIBRARY = torch.library.Library("cannbot_dsl_mla_prolog_v4_arch92", "FRAGMENT")
    for name, schema, implementation in schemas:
        _LIBRARY.define(schema)
        impl(_LIBRARY, name, "PrivateUse1")(_with_torch_dfx(implementation))
        torch.library.register_fake("cannbot_dsl_mla_prolog_v4_arch92::" + name)(
            _with_torch_dfx(mla_prolog_v2_fake)
        )


if hasattr(torch, "library"):
    register_torch()


def _is_graph_capturing(device):
    npu = torch.npu
    if device.index is None or device.index == npu.current_device():
        return npu.is_current_stream_capturing()
    with npu.device(device):
        return npu.is_current_stream_capturing()


# Checked Eager entry. Preserve enum validation before entering the dispatcher.
def mla_prolog_v2(
    x: torch.Tensor,
    wqa: torch.Tensor,
    wqb: torch.Tensor,
    wkva: torch.Tensor,
    wkb: torch.Tensor,
    norm_weight_qa: torch.Tensor,
    norm_weight_kva: torch.Tensor,
    kv_cache: torch.Tensor,
    cache_index: torch.Tensor,
    qkv_quant_mode: QkvQuantMode,
    *,
    quant_scale_kv: Optional[torch.Tensor] = None,
    rope_sin: Optional[torch.Tensor] = None,
    rope_cos: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-5,
    cache_mode: CacheMode = CacheMode.PA_BSND,
    qr_scale: float = 1.0,
    kvr_scale: float = 1.0,
    rope_mode: RopeMode = RopeMode.ROPE_INTERLEAVE_HALF,
    return_qr: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Public Eager, ACLGraph and torch.compile entry.

    The schema serializes the three enums as integers. Cache mutation is
    declared by Tensor(a!); this entry does not clone or return Cache.
    Callers guarantee valid Cache indices and a finite quant_scale_kv when used.
    Manual capture and torch.compile use asynchronous graph dispatch.
    """
    validate_mode_enums(qkv_quant_mode, cache_mode, rope_mode)
    validate_return_qr(return_qr)
    validate_scalar_types(norm_eps, qr_scale, kvr_scale)
    dispatch = (
        torch.ops.cannbot_dsl_mla_prolog_v4_arch92._mla_prolog_v2_graph.default
        if torch.compiler.is_compiling()
        or (
            isinstance(x, torch.Tensor)
            and x.device.type in ("npu", "privateuseone")
            and _is_graph_capturing(x.device)
        )
        else torch.ops.cannbot_dsl_mla_prolog_v4_arch92.mla_prolog_v2.default
    )
    return dispatch(
        x,
        wqa,
        wqb,
        wkva,
        wkb,
        norm_weight_qa,
        norm_weight_kva,
        kv_cache,
        cache_index,
        quant_scale_kv=quant_scale_kv,
        rope_sin=rope_sin,
        rope_cos=rope_cos,
        norm_eps=norm_eps,
        qkv_quant_mode=qkv_quant_mode.value,
        cache_mode=cache_mode.value,
        qr_scale=qr_scale,
        kvr_scale=kvr_scale,
        rope_mode=rope_mode.value,
        return_qr=return_qr,
    )


# Compatibility name; registration and graph routing stay behind the public API.
torch_mla_prolog_v2 = mla_prolog_v2

for _entry in (mla_prolog_v2, mla_prolog_v2_native):
    _entry.QkvQuantMode = QkvQuantMode
    _entry.CacheMode = CacheMode
    _entry.RopeMode = RopeMode
