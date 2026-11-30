"""BF16 Cube GMM for routed and shared experts."""

import cannbotdsl as dsl
from cannbotdsl import dtypes


MTILE = 256
NTILE = 256
KTILE = 64
_L1_KTILE = 4 * KTILE
_HALF_NTILE = NTILE // 2
_BF16_BYTES = 2
_BF16_NZ_INNER_K = 16
_FP32_BYTES = 4
_RING_DEPTH = 2
_L0C_HALF_BYTES = MTILE * _HALF_NTILE * _FP32_BYTES


def _operand_ring(storage, start, slot_bytes):
    return dsl.make_ring_buffer(
        tuple(
            storage[start + index * slot_bytes : start + (index + 1) * slot_bytes,]
            for index in range(_RING_DEPTH)
        )
    )


class Bf16GmmResources:
    def __init__(self):
        a_l1_slot = MTILE * _L1_KTILE * _BF16_BYTES
        b_l1_slot = NTILE * _L1_KTILE * _BF16_BYTES
        a_l0_slot = MTILE * KTILE * _BF16_BYTES
        b_l0_slot = NTILE * KTILE * _BF16_BYTES
        l1 = dsl.L1.view((_RING_DEPTH * (a_l1_slot + b_l1_slot),), dtype=dtypes.uint8)
        l0a = dsl.L0A.view((_RING_DEPTH * a_l0_slot,), dtype=dtypes.uint8)
        l0b = dsl.L0B.view((_RING_DEPTH * b_l0_slot,), dtype=dtypes.uint8)
        self.a_l1 = _operand_ring(l1, 0, a_l1_slot)
        self.b_l1 = _operand_ring(l1, _RING_DEPTH * a_l1_slot, b_l1_slot)
        self.a_l0 = _operand_ring(l0a, 0, a_l0_slot)
        self.b_l0 = _operand_ring(l0b, 0, b_l0_slot)
        self.c_l0 = dsl.make_buffer(
            dsl.L0C.view((2 * _L0C_HALF_BYTES,), dtype=dtypes.uint8)
        )


@dsl.jit
def _bf16_nz(storage, rows, columns):
    return storage.reinterpret(
        dtypes.bfloat16,
        dsl.make_layout((rows, columns), stride=(columns, 1)),
        data_format="nz",
    )


@dsl.jit
def _copy_bf16_nz_weight(
    slot, weight, expert, n_offset, columns, k_offset, k_span, gate_width, options
):
    # Keep the full N pitch within each physical K block in both GM and L1.
    experts, full_k_blocks, full_n, _ = weight.shape
    inner_k = _BF16_NZ_INNER_K
    k_blocks = k_span // inner_k
    k_start = expert * full_k_blocks + k_offset // inner_k
    n_lanes = columns * inner_k
    source = weight.view((experts * full_k_blocks, full_n * inner_k))
    destination = slot.reinterpret(
        dtypes.bfloat16, dsl.make_layout((k_blocks, n_lanes)), data_format="nd"
    )
    if dsl.const_expr(gate_width > 0):
        half_lanes = _HALF_NTILE * inner_k
        for half in dsl.range_constexpr(2):
            start = (n_offset + half * gate_width) * inner_k
            dsl.mem_copy(
                destination[0:k_blocks, half * half_lanes : (half + 1) * half_lanes],
                source[k_start : k_start + k_blocks, start : start + half_lanes],
                options=options,
            )
    else:
        start = n_offset * inner_k
        dsl.mem_copy(
            destination,
            source[k_start : k_start + k_blocks, start : start + n_lanes],
            options=options,
        )


@dsl.jit
def _accumulate_bf16(
    pool,
    a_l0,
    b_l1,
    out_gm,
    row0,
    col0,
    m_valid,
    n_valid,
    n_strip,
    n_capacity,
    k_strip,
    c_offset,
    first_k,
    final_k,
    to_ub=False,
):
    b_l0 = _bf16_nz(pool.b_l0.next_write(), n_valid, KTILE)
    dsl.mem_copy(b_l0, dsl.tile_slice(b_l1, (n_capacity, KTILE), (n_strip, k_strip)))
    accumulator = pool.c_l0.reinterpret(
        dtypes.float32,
        dsl.make_layout((m_valid, n_valid), stride=(n_valid, 1)),
        offset=c_offset,
        data_format="nz",
    )
    unit_flag = 2
    if final_k:
        unit_flag = 3
    result = dsl.matmul(
        accumulator, a_l0, b_l0.permute(1, 0), init=first_k, unit_flag=unit_flag
    )
    if final_k:
        out = out_gm[row0 : row0 + m_valid, col0 : col0 + n_valid]
        if dsl.const_expr(to_ub):
            dsl.mem_copy(
                out,
                dsl.convert(result, dtypes.bfloat16),
                options=dsl.copy_options(unit_flag=3, dst_subblock=0),
            )
        else:
            dsl.mem_copy(
                out,
                dsl.convert(result, dtypes.bfloat16),
                options=dsl.copy_options(unit_flag=3),
            )


@dsl.jit
def _gmm_bf16_l1_tile(
    pool,
    a_gm,
    w_gm,
    out_gm,
    row0,
    col0,
    expert,
    weight_col0,
    m_valid,
    n_valid,
    k_offset,
    k_span,
    k_total,
    split_l0,
    gate_width=0,
    cache_policy=0,
):
    a_l1 = _bf16_nz(pool.a_l1.next_write(), m_valid, k_span)
    b_slot = pool.b_l1.next_write()
    b_l1 = _bf16_nz(b_slot, n_valid, k_span)
    dsl.mem_copy(a_l1, a_gm[row0 : row0 + m_valid, k_offset : k_offset + k_span])
    # Match the native whole-expert policy on W only. A uses the normal cache mode.
    weight_copy = dsl.copy_options(l2_cache_ctl=cache_policy)
    if dsl.const_expr(w_gm.rank == 4):
        _copy_bf16_nz_weight(
            b_slot,
            w_gm,
            expert,
            weight_col0,
            n_valid,
            k_offset,
            k_span,
            gate_width,
            weight_copy,
        )
    else:
        experts, full_n, _ = w_gm.shape
        weight = w_gm.view((experts * full_n, k_total))
        weight_row0 = expert * full_n + weight_col0
        if dsl.const_expr(gate_width > 0):
            for half in dsl.range_constexpr(2):
                start = weight_row0 + half * gate_width
                dsl.mem_copy(
                    dsl.tile_slice(b_l1, (_HALF_NTILE, k_span), (half, 0)),
                    weight[start : start + _HALF_NTILE, k_offset : k_offset + k_span],
                    options=weight_copy,
                )
        else:
            dsl.mem_copy(
                b_l1,
                weight[
                    weight_row0 : weight_row0 + n_valid, k_offset : k_offset + k_span
                ],
                options=weight_copy,
            )

    for k_strip in dsl.range(k_span // KTILE):
        k_first = k_offset + k_strip * KTILE
        first_k = k_first == 0
        final_k = k_first + KTILE == k_total
        a_l0 = _bf16_nz(pool.a_l0.next_write(), m_valid, KTILE)
        dsl.mem_copy(a_l0, dsl.tile_slice(a_l1, (MTILE, KTILE), (0, k_strip)))
        if dsl.const_expr(gate_width > 0):
            _accumulate_bf16(
                pool,
                a_l0,
                b_l1,
                out_gm,
                0,
                0,
                m_valid,
                _HALF_NTILE,
                0,
                _HALF_NTILE,
                k_strip,
                0,
                first_k,
                final_k,
                True,
            )
            _accumulate_bf16(
                pool,
                a_l0,
                b_l1,
                out_gm,
                0,
                _HALF_NTILE,
                m_valid,
                _HALF_NTILE,
                1,
                _HALF_NTILE,
                k_strip,
                _L0C_HALF_BYTES,
                first_k,
                final_k,
                True,
            )
        elif dsl.const_expr(split_l0):
            left = n_valid
            if left > _HALF_NTILE:
                left = _HALF_NTILE
            _accumulate_bf16(
                pool,
                a_l0,
                b_l1,
                out_gm,
                row0,
                col0,
                m_valid,
                left,
                0,
                _HALF_NTILE,
                k_strip,
                0,
                first_k,
                final_k,
            )
            if n_valid > _HALF_NTILE:
                _accumulate_bf16(
                    pool,
                    a_l0,
                    b_l1,
                    out_gm,
                    row0,
                    col0 + _HALF_NTILE,
                    m_valid,
                    n_valid - _HALF_NTILE,
                    1,
                    _HALF_NTILE,
                    k_strip,
                    _L0C_HALF_BYTES,
                    first_k,
                    final_k,
                )
        else:
            _accumulate_bf16(
                pool,
                a_l0,
                b_l1,
                out_gm,
                row0,
                col0,
                m_valid,
                n_valid,
                0,
                NTILE,
                k_strip,
                0,
                first_k,
                final_k,
            )


@dsl.jit
def _gmm_bf16(
    pool,
    a_gm,
    weight,
    out_gm,
    expert,
    row0,
    col0,
    m_valid,
    n_valid,
    k,
    split_l0,
    cache_policy,
):
    if dsl.const_expr(k >= _L1_KTILE):
        for k_offset in dsl.range(0, k // _L1_KTILE * _L1_KTILE, _L1_KTILE):
            _gmm_bf16_l1_tile(
                pool,
                a_gm,
                weight,
                out_gm,
                row0,
                col0,
                expert,
                col0,
                m_valid,
                n_valid,
                k_offset,
                _L1_KTILE,
                k,
                split_l0,
                cache_policy=cache_policy,
            )
    if dsl.const_expr(k % _L1_KTILE != 0):
        _gmm_bf16_l1_tile(
            pool,
            a_gm,
            weight,
            out_gm,
            row0,
            col0,
            expert,
            col0,
            m_valid,
            n_valid,
            k // _L1_KTILE * _L1_KTILE,
            k % _L1_KTILE,
            k,
            split_l0,
            cache_policy=cache_policy,
        )


@dsl.jit
def gmm_bf16_tile(
    pool,
    a_gm,
    w_gm,
    out_gm,
    expert,
    row0,
    col0,
    m_valid,
    k,
    n,
    problem_m=None,
    cache_policy=0,
):
    """Write one BF16 tile from A[M,K] and ND or prepacked NZ weights.

    The caller owns the tile and supplies a positive row count at most MTILE.
    Columns are NTILE-aligned, N is 16-aligned and K is KTILE-aligned.
    Use the whole expert's M for problem_m, including other waves.
    """
    n_valid = min(n, NTILE)
    if dsl.const_expr(n > NTILE and n % NTILE != 0):
        if col0 == n // NTILE * NTILE:
            n_valid = n % NTILE
    if dsl.const_expr(k > _L1_KTILE and n >= NTILE and problem_m is not None):
        if problem_m > MTILE:
            _gmm_bf16(
                pool,
                a_gm,
                w_gm,
                out_gm,
                expert,
                row0,
                col0,
                m_valid,
                n_valid,
                k,
                True,
                cache_policy,
            )
        else:
            _gmm_bf16(
                pool,
                a_gm,
                w_gm,
                out_gm,
                expert,
                row0,
                col0,
                m_valid,
                n_valid,
                k,
                False,
                cache_policy,
            )
    else:
        _gmm_bf16(
            pool,
            a_gm,
            w_gm,
            out_gm,
            expert,
            row0,
            col0,
            m_valid,
            n_valid,
            k,
            False,
            cache_policy,
        )


@dsl.jit
def gmm_bf16_gate_up(
    pool, a, w, ub, expert, row, column, rows, hidden, intermediate, cache_policy=0
):
    """Pair 128 gate columns with 128 up columns in the AIV0 FIX slot."""
    output = ub.reinterpret(
        dtypes.bfloat16, dsl.make_layout((rows, NTILE), stride=(NTILE, 1))
    )
    for k in dsl.range(0, hidden, _L1_KTILE):
        _gmm_bf16_l1_tile(
            pool,
            a,
            w,
            output,
            row,
            0,
            expert,
            column,
            rows,
            NTILE,
            k,
            _L1_KTILE,
            hidden,
            True,
            intermediate,
            cache_policy,
        )
