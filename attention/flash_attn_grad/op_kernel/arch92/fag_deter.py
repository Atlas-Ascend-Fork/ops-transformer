# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""arch92 确定性非 swizzle 分核：核上闭式，不读 metadata。

(j, r) 1-based，k = coreNum，m = s1Outer，n = s2Outer，b = B*N2。
mask_mode 是 tilingkey，只编当前 mask；gSize 运行期，MHA/GQA 两路都编、
运行期 ``if g == 1`` 只执行一路（两路全算再 select 会把单次解码撑到
~2000 条指令）。同一物理轮内各核的有效块在 dq / dk / dv 上互不相交，
跨轮由主循环的 FIX token 定序，两者合起来给出与执行顺序无关的累加次序。
"""

import pypto_pro.language as pl

# 任务网格：一个 s1 块 256 行、一个 s2 块 128 列，与 metadata 的 BASE_M/BASE_N 一致。
CUBE_BASEM = 256
CUBE_BASEN = 128

# ==================================================================
# FAG deterministic metadata plan (arch35-style consumption)
# ------------------------------------------------------------------
# 非确定性档的“分核”由 metadata 预算、kernel 直接读 blockStart/End。确定性
# 不能直接用那个 balanced 分核（分核顺序会改 fp 累加次序），所以要在 metadata
# 里产出确定性 plan，再由 kernel 读。plan 由 AICPU 的 GenFagDeterMetadata()
# 生成并序列化到 metadata 张量（optiling::fag_deter，见
# attention/flash_attn_metadata/op_kernel_aicpu/flash_attn_metadata.h）。
#
# 目录：metadata[10] = plan 起始的 int32 词下标；metadata[11] = 目录 magic
# 0x46414733。plan 体是 int64 数组：plan 词 W 在 int32 下标 off+2W / off+2W+1。
#   word0 = 0x4641474D45544132 (METADATA_MAGIC), word1 = 2, word2 = 23616
#   header 占 16 词；数组区 PlanWords[84,1347) 拷到 output[bank + (W-84)]；
#   标量区 PlanWords[0,84) 拷到 output[scalar + W]。
#   bank = 16 + mask_bank*1467；scalar = bank + 1263 + sink*102。
# 关键字段（PlanWords 词下标）：
#   deterPrefix=300, deterPrefixAlign=432, deterPrefix0=564, deterPrefix1=696,
#   deterPrefix2=828；maxRound=41, coreDivide=40, prefixStep=44, sparseType=29。
# 这些偏移与 AscendC arch92 device CalTNDDenseIndex 使用的
# deterPrefix0/1/2、deterMaxRound、deterPrefixStep 同义。
# 任一 magic/version/大小不匹配时，调用方回退现有 cu_seqlens 现算，保证精度。
META_FAG_DIR_OFFSET_INDEX = 10
META_FAG_DIR_MAGIC_INDEX = 11
META_FAG_DIR_MAGIC = 0x46414733
META_PLAN_MAGIC = 0x4641474D45544132
META_PLAN_VERSION = 2
META_PLAN_BYTES = 23616
META_PLAN_HEADER_WORDS = 16
META_PLAN_ARRAY_BEGIN = 84
META_PLAN_ARRAY_END = 1347
META_PLAN_ARRAY_WORDS = META_PLAN_ARRAY_END - META_PLAN_ARRAY_BEGIN  # 1263
META_PLAN_SCALAR_WORDS = 102
META_PLAN_SINK_VARIANTS = 2
META_PLAN_BANK_WORDS = (
    META_PLAN_ARRAY_WORDS + META_PLAN_SINK_VARIANTS * META_PLAN_SCALAR_WORDS
)  # 1467
META_PREFIX_LEN = 132
_PLAN_W_MAXROUND = 41
PLAN_W_MAXROUND = _PLAN_W_MAXROUND
_PLAN_W_COREDIVIDE = 40
_PLAN_W_PREFIXSTEP = 44
_PLAN_W_SPARSETYPE = 29
_PLAN_W_DETERTYPE = 30
_PLAN_W_DETERPREFIX = 300
_PLAN_W_DETERPREFIXALIGN = 432
_PLAN_W_DETERPREFIX0 = 564
_PLAN_W_DETERPREFIX1 = 696
_PLAN_W_DETERPREFIX2 = 828
# Public aliases bound into the kernel module by ``_bind_helpers``.
PLAN_W_COREDIVIDE = _PLAN_W_COREDIVIDE
PLAN_W_PREFIXSTEP = _PLAN_W_PREFIXSTEP
PLAN_W_DETERTYPE = _PLAN_W_DETERTYPE
PLAN_W_DETERPREFIX0 = _PLAN_W_DETERPREFIX0
PLAN_W_DETERPREFIX1 = _PLAN_W_DETERPREFIX1
PLAN_W_DETERPREFIX2 = _PLAN_W_DETERPREFIX2


def _plan_read(meta, off, out_word):
    """读 metadata 里 plan 负载的第 out_word 个 int64（int32 视图，低位在 off+2W）。"""
    low = pl.astype(pl.getval(meta, off + out_word * 2), pl.DT_INT64)
    high = pl.astype(pl.getval(meta, off + out_word * 2 + 1), pl.DT_INT64)
    if low < 0:
        low = low + 4294967296
    return high * 4294967296 + low


def _eq_const(v, c):
    """v==c ? 1 : 0（magic/size 严格相等校验，避免误判为有效 plan）。"""
    d = v - c
    return pl.min(pl.max(d + 1, 0), 1) * pl.min(pl.max(1 - d, 0), 1)


eq_const = _eq_const


def meta_plan_offset(meta):
    """返回有效 plan 的 int32 起始下标；无效返回 -1（调用方回退现算）。"""
    off = pl.astype(pl.getval(meta, META_FAG_DIR_OFFSET_INDEX), pl.DT_INT64)
    dir_magic = pl.astype(pl.getval(meta, META_FAG_DIR_MAGIC_INDEX), pl.DT_INT64)
    if dir_magic < 0:
        dir_magic = dir_magic + 4294967296
    ok = _eq_const(dir_magic, META_FAG_DIR_MAGIC) * pl.min(pl.max(off, 0), 1)
    if ok == 1:
        ok = ok * _eq_const(_plan_read(meta, off, 0), META_PLAN_MAGIC)
        ok = ok * _eq_const(_plan_read(meta, off, 1), META_PLAN_VERSION)
        ok = ok * _eq_const(_plan_read(meta, off, 2), META_PLAN_BYTES)
    return off * ok + (-1) * (1 - ok)


def meta_plan_scalar(meta, off, mask_bank, sink, plan_word):
    """读 PlanWords 头部标量字段（plan_word<84，如 maxRound=41/prefixStep=44）。"""
    if off < 0:
        return pl.astype(-1, pl.DT_INT64)
    base = (
        META_PLAN_HEADER_WORDS
        + mask_bank * META_PLAN_BANK_WORDS
        + META_PLAN_ARRAY_WORDS
        + sink * META_PLAN_SCALAR_WORDS
    )
    return _plan_read(meta, off, base + plan_word)


def meta_plan_prefix(meta, off, mask_bank, plan_word, index):
    """读 deterPrefix*/deterPrefixAlign 数组字段第 index 个元素。"""
    if off < 0:
        return pl.astype(-1, pl.DT_INT64)
    base = (
        META_PLAN_HEADER_WORDS
        + mask_bank * META_PLAN_BANK_WORDS
        + (plan_word - META_PLAN_ARRAY_BEGIN)
    )
    return _plan_read(meta, off, base + index)


def _ceil(a, b):
    bb = pl.max(b, 1)
    return ((a + bb - 1) // bb) * pl.min(pl.max(b, 0), 1)


def _ceil_tz(a, b):
    """C++ ``Ceil(a,b)=(a+b-1)/b``，有符号除法向零截断。只用于 band token→p/q。

    不改 ``_ceil()``：其它路径仍用 Python ``//`` 向下取整。
    """
    bb = pl.max(b, 1)
    num = a + bb - 1
    neg = pl.min(pl.max(-num, 0), 1)
    pos_q = num // bb
    neg_q = -((-num) // bb)
    return (pos_q * (1 - neg) + neg_q * neg) * pl.min(pl.max(b, 0), 1)


def _nz(v, m):
    eq0 = 1 - pl.min(pl.max(v, 0), 1)
    return v * (1 - eq0) + m * eq0


def _gcd(a, b):
    """欧几里得，真实 while。解码入参是形状派生的小数值，1~3 步收敛。

    旧实现固定 64 步 ``pl.range``（每次调用 ~1000 条动态指令）是怕主循环
    里套 while；_isqrt 的 while 已在同一条解码链上跑通，据此改真实循环。
    """
    x = pl.max(a, 0)
    y = pl.max(b, 0)
    while y > 0:
        t = x % y
        x = y
        y = t
    return x


def _isqrt(n):
    out = 0
    if n > 0:
        x = n
        y = (x + 1) // 2
        while y < x:
            x = y
            y = (x + n // x) // 2
        out = x
    return out


def _in_range(v, lo, hi):
    return pl.min(pl.max(v + 1 - lo, 0), 1) * pl.min(pl.max(hi + 1 - v, 0), 1)


def _le(lhs, rhs):
    """Return 1 when ``lhs <= rhs`` and 0 otherwise (Scalar friendly)."""
    return pl.min(pl.max(rhs - lhs + 1, 0), 1)


def _lt(lhs, rhs):
    """Return 1 when ``lhs < rhs`` and 0 otherwise (Scalar friendly)."""
    return pl.min(pl.max(rhs - lhs, 0), 1)


def select_gqa_dense_round(k, m, n, b, g):
    """Mirror AscendC ``SelectGQADenseSchedule`` on device."""
    gg = pl.max(g, 1)
    kk = pl.min(pl.min(k, b * gg * m), b * n)
    kk_safe = pl.max(kk, 1)
    base = pl.max(pl.max(_ceil(b * n * gg, kk_safe), _ceil(n, m)), gg)
    candidate = _ceil(base, gg) * gg
    batch_head = pl.max(b * gg, 1)
    base_period = batch_head // pl.max(_gcd(batch_head, base), 1)
    candidate_period = batch_head // pl.max(_gcd(batch_head, candidate), 1)
    candidate_invalid = kk * candidate - b * n * gg

    # Keep 100/25 in lockstep with the AscendC host selector.
    round_cost_ok = _le((candidate - base) * 100, base * 25)
    invalid_cost_ok = _le(candidate_invalid * 100, kk * candidate * 25)
    locality_better = _lt(candidate_period, base_period) * _lt(candidate_period, kk)
    row_offset_enough = _le(_ceil(kk, candidate_period), m)
    use_candidate = (
        round_cost_ok * invalid_cost_ok * locality_better * row_offset_enough
    )
    return base + (candidate - base) * use_candidate


def cal_dense(k, m, n, b, j, r):
    k = pl.min(k, b * m)
    mm = pl.max(m, 1)
    bb = pl.max(b, 1)
    p = (_ceil(r, mm) - 1) * k + j
    w = _nz(p % bb, bb)
    y = _ceil(p, bb)
    y1 = _nz(y % mm, mm)
    r1 = _nz(r % mm, mm)
    x = y1 + r1 - 1
    overx = pl.min(pl.max(x - m, 0), 1)
    x = x - m * overx
    ok = (
        _in_range(k, 1, k)
        * _in_range(m, 1, m)
        * _in_range(n, 1, n)
        * _in_range(b, 1, b)
        * _in_range(j, 1, k)
        * _in_range(w, 1, b)
        * _in_range(x, 1, m)
        * _in_range(y, 1, n)
    )
    w = w * ok + (-1) * (1 - ok)
    return w, x * ok, y * ok


def cal_gqa_dense(k, m, n, b, core_id, round_id, g, dense_round=0):
    k = pl.min(pl.min(k, b * g * m), b * n)
    rmax_def = pl.max(pl.max(_ceil(b * n * g, k), _ceil(n, m)), g)
    use_dr = pl.min(pl.max(dense_round, 0), 1)
    rmax = dense_round * use_dr + rmax_def * (1 - use_dr)
    ok = _in_range(core_id, 1, k) * _in_range(round_id, 1, rmax * m)
    idx = (core_id - 1) * rmax + _ceil(round_id, m)
    local_id = _nz(round_id % pl.max(m, 1), pl.max(m, 1))
    ok = ok * pl.min(pl.max(g * n * b + 1 - idx, 0), 1)
    nbg = pl.max(b * g, 1)
    gg = pl.max(g, 1)
    b_id = _ceil(_nz(idx % nbg, nbg), gg)
    y = _ceil(idx, nbg)
    w = _nz(idx % gg, gg)
    gcd = pl.max(_gcd(nbg, rmax), 1)
    t1 = rmax // gcd
    t2 = nbg // gcd
    t1_new = t1 * m
    t1s = pl.max(t1, 1)
    t1n = pl.max(t1_new, 1)
    y1 = _nz(y % t1n, t1n)
    offset = _ceil(y1, t1s)
    use = pl.min(pl.max(n - t1_new, 0), 1)
    n1 = _nz(n % t1n, t1n)
    use2 = use * pl.min(pl.max(n - n1 + 1 - y, 0), 1)
    delta = _ceil(y, t1n)
    idx2 = idx + delta
    lim = (delta - 1) * t2 * m * rmax + offset * t2 * rmax
    wrap = pl.min(pl.max(idx2 - lim, 0), 1)
    idx2 = idx2 - t2 * rmax * wrap
    b_id2 = _ceil(_nz(idx2 % nbg, nbg), gg)
    w2 = _nz(idx2 % gg, gg)
    y2 = _ceil(idx2, nbg)
    b_id = b_id * (1 - use2) + b_id2 * use2
    w = w * (1 - use2) + w2 * use2
    y = y * (1 - use2) + y2 * use2
    x = local_id + offset - 1
    overx = pl.min(pl.max(x - m, 0), 1)
    x = x - m * overx
    outw = (w + (b_id - 1) * g) * ok + (-1) * (1 - ok)
    return outw, x * ok, y * ok


def cal_gqa_dense_no_tune(k, m, n, b, core_id, round_id, g):
    k = pl.min(pl.min(k, b * g * m), b * n)
    rmax = pl.max(pl.max(_ceil(b * n * g, k), _ceil(n, m)), g)
    ok = _in_range(core_id, 1, k) * _in_range(round_id, 1, rmax * m)
    mm = pl.max(m, 1)
    idx = (core_id - 1) * rmax + _ceil(round_id, mm)
    local_id = _nz(round_id % mm, mm)
    ok = ok * pl.min(pl.max(g * n * b + 1 - idx, 0), 1)
    nbg = pl.max(b * g, 1)
    gg = pl.max(g, 1)
    b_id = _ceil(_nz(idx % nbg, nbg), gg)
    w = _nz(idx % gg, gg) + (b_id - 1) * gg
    outw = w * ok + (-1) * (1 - ok)
    return outw, local_id * ok, _ceil(idx, nbg) * ok


def _causal_g2k(k, j, a, l1, offset):
    odd = j % 2
    y_near = j + offset
    y_far = 2 * k + 1 - j + offset

    odd_near = _le(a, l1 - j + 1)
    x_odd_near = y_near + a - 1
    x_odd_far = y_far + 2 * l1 - 2 * k + 1 - a
    x_odd = x_odd_near * odd_near + x_odd_far * (1 - odd_near)
    y_odd = y_near * odd_near + y_far * (1 - odd_near)

    even_near = _le(l1 - 2 * k + 1 + j, a)
    x_even_near = y_near + 2 * l1 - 2 * k + 1 - a
    x_even_far = y_far + a - 1
    x_even = x_even_near * even_near + x_even_far * (1 - even_near)
    y_even = y_near * even_near + y_far * (1 - even_near)

    x = x_odd * odd + x_even * (1 - odd)
    y = y_odd * odd + y_even * (1 - odd)
    return 0, x, y


def _causal_no_rec(k, m, n, j, r):
    nmod = n % 2
    odd = j % 2
    odd_near = _le(r + j, n + 1)
    x_odd_near = r + j - 1
    x_odd_far = 2 * n + 2 - j - r
    y_far = n + 3 - j - nmod
    x_odd = x_odd_near * odd_near + x_odd_far * (1 - odd_near)
    y_odd = j * odd_near + y_far * (1 - odd_near)

    even_near = _le(j, r + 1 - nmod)
    x_even_near = n + j - r - 1 + nmod
    x_even_far = n + 2 + r - j - nmod
    x_even = x_even_near * even_near + x_even_far * (1 - even_near)
    y_even = j * even_near + y_far * (1 - even_near)

    x = x_odd * odd + x_even * (1 - odd)
    y = y_odd * odd + y_even * (1 - odd)
    valid = _le(j, (n // 2) + 1) * _in_range(y, 1, m) * _le(y, x) * _le(x, m)
    return -(1 - valid), x * valid, y * valid


def _causal_rec(k, m, n, j, r):
    use_g2k = _lt(2 * k, m + 1) * _lt(k, n)
    _wg, xg, yg = _causal_g2k(k, j, r, m, 0)
    _wn, xn, yn = _causal_no_rec(k, m, m, j, r)
    x = xg * use_g2k + xn * (1 - use_g2k)
    y = yg * use_g2k + yn * (1 - use_g2k)
    valid = _in_range(y, 1, n) * _le(y, x) * _le(x, m)
    return -(1 - valid), x * valid, y * valid


def _causal_single(k, m, n, j, r):
    invalid = _pack_wxy(-1, 0, 0, m, n)
    out = invalid
    if k >= (n // 2) + 1:
        w, x, y = _causal_rec(k, m, n, j, r)
        out = _pack_wxy(w, x, y, m, n)
    else:
        ell = n % k
        t1 = n // (2 * k)
        t3 = (n // k) % 2
        bound1 = (2 * m + 1) * t1 - 2 * k * t1 * t1
        if r <= bound1:
            disc = (2 * m + 1) * (2 * m + 1) - 8 * k * r
            i = _ceil((2 * m + 1) - _isqrt(disc), 4 * k)
            rm = (2 * m + 1) * (i - 1) - 2 * k * (i - 1) * (i - 1)
            offset = 2 * k * (i - 1)
            w, x, y = _causal_g2k(k, j, r - rm, m - 2 * k * (i - 1), offset)
            out = _pack_wxy(w, x, y, m, n)
        else:
            rem = t3 * k + ell
            if rem > 0:
                l1 = m - n + rem
                a = r - bound1
                if t3 == 0 and j <= rem:
                    y = 2 * k * t1 + j
                    out = _pack_wxy(0, y + a - 1, y, m, n)
                elif t3 == 1:
                    w, x, y = _causal_rec(k, l1, l1, j, a)
                    if w != -1:
                        sh = 2 * k * t1
                        out = _pack_wxy(0, x + sh, y + sh, m, n)
                    else:
                        out = invalid
                else:
                    out = invalid
            else:
                out = invalid
    return out


def _pack_wxy(w, x, y, m, n):
    """Encode a dynamic ``(w, x, y)`` result as one scalar.

    PyPTO cannot tuple-unpack helpers with several control-flow returns.  A
    zero packed value represents ``(-1, 0, 0)``; valid coordinates are
    losslessly encoded with a base larger than either outer dimension.
    """
    base = pl.max(pl.max(m, n), 0) + 1
    packed = ((w + 1) * base + x) * base + y
    # Formulas fed by PyPTO INDEX values and DT_INT64 values both render as
    # ``int64_t`` but are distinct IR scalar types and cannot share a phi.
    return pl.astype(packed, pl.DT_INT64)


def _unpack_wxy(packed, m, n):
    base = pl.max(pl.max(m, n), 0) + 1
    y = packed % base
    x = (packed // base) % base
    w = packed // (base * base) - 1
    return w, x, y


def _causal_tail_packed(k, m, n, b1, b2, j, a4, t, ell, delta):
    """Map the causal remainder with a fully typed single return slot."""
    invalid = _pack_wxy(-1, 0, 0, m, n)
    p = _ceil(ell, 2)
    ell1 = ell + 1 - (ell % 2)
    block = (b2 * p) // k
    res0 = (b2 * p) % k
    den = ell1 + 2 * delta
    if a4 > block * den and res0 <= k // 2:
        offs = a4 - block * den
        if j >= 1 and j <= res0:
            limit = (res0 - j) // b2 + _ceil(ell1, 2) + delta
            if offs <= limit:
                w = _nz((k * ((a4 - 1) // den) + j) % b2, b2)
                y = p - (res0 - j) // b2
                x = y + offs - 1
                if y >= 1 and y <= ell and y <= x and x <= (ell + delta):
                    out = _pack_wxy(b1 * k + w, x + t * k, y + t * k, m, n)
                else:
                    out = invalid
            else:
                out = invalid
        elif k - res0 + 1 <= j and j <= k:
            idx = j - (k - res0 + 1)
            limit = (ell1 - 1) // 2 - idx // b2 + delta
            if offs <= limit:
                w = _nz((k * ((a4 - 1) // den) + k + 1 - j) % b2, b2)
                y = p + 1 + idx // b2
                x = y + offs - 1
                if y >= 1 and y <= ell and y <= x and x <= (ell + delta):
                    out = _pack_wxy(b1 * k + w, x + t * k, y + t * k, m, n)
                else:
                    out = invalid
            else:
                out = invalid
        else:
            out = invalid
    else:
        w = _nz((k * ((a4 - 1) // den) + j) % b2, b2)
        gg = _ceil(k * ((a4 - 1) // den) + j, b2)
        if gg >= 1 and gg <= p:
            a5 = _nz(a4 % den, den)
            odd = gg % 2
            y_far = ell + 1 + (ell % 2) - gg
            odd_near = _le(a5, ell - gg + 1 + delta)
            x_odd_near = gg + a5 - 1
            x_odd_far = 2 * ell + 2 * delta + 2 - gg - a5
            x_odd = x_odd_near * odd_near + x_odd_far * (1 - odd_near)
            y_odd = gg * odd_near + y_far * (1 - odd_near)
            even_near = _le(gg + 1 + delta - (ell % 2), a5)
            x_even_near = gg + ell + 2 * delta + 1 - (ell % 2) - a5
            x_even_far = a5 + ell - gg + (ell % 2)
            x_even = x_even_near * even_near + x_even_far * (1 - even_near)
            y_even = gg * even_near + y_far * (1 - even_near)
            x0 = x_odd * odd + x_even * (1 - odd)
            y0 = y_odd * odd + y_even * (1 - odd)
            if y0 >= 1 and y0 <= ell and y0 <= x0 and x0 <= ell + delta:
                out = _pack_wxy(b1 * k + w, x0 + t * k, y0 + t * k, m, n)
            else:
                out = invalid
        else:
            out = invalid
    return out


def cal_causal(k, m, n, b, j, r):
    invalid = _pack_wxy(-1, 0, 0, m, n)
    out = invalid
    b1 = b // k
    b2 = b % k
    delta = m - n
    size_tri = n * (m + delta + 1) // 2
    rm1 = b1 * size_tri
    if r <= rm1:
        a = _nz(r % size_tri, size_tri)
        w = _ceil(r, size_tri) + b1 * (j - 1)
        n1 = n // 2 * 2
        leng = 2 * m - n1 + 1
        rm_local = (n1 * leng) // 2
        in_main = _le(a, rm_local)
        y_main = _ceil(a, leng)
        r1 = _nz(a % leng, leng)
        x_main = r1 + y_main - 1
        reflect = _lt(m, x_main)
        x_main = x_main * (1 - reflect) + (2 * m + 1 - x_main) * reflect
        y_main = y_main * (1 - reflect) + (n1 + 1 - y_main) * reflect
        y = y_main * in_main + n * (1 - in_main)
        x = x_main * in_main + (a - rm_local - 1 + n) * (1 - in_main)
        w = ((w - 1) % b1) * k + (w - 1) // b1 + 1
        w = ((w - 1) // k) * k + ((y - 1 + (w - 1)) % k) + 1
        out = _pack_wxy(w, x, y, m, n)
    else:
        t = n // k
        ell = n % k
        a2 = r - rm1
        half = b2 // 2
        rm2 = (2 * m - t * k + 1) * t * half
        if a2 >= 1 and a2 <= rm2:
            wsub, xsub, ysub = cal_dense(k, 2 * m - t * k + 1, t * k, half, j, a2)
            max_x = 2 * m - t * k + 1
            if (
                xsub >= 1
                and xsub <= max_x
                and ysub >= 1
                and ysub <= t * k
                and wsub >= 1
                and wsub <= half
            ):
                upper = _le(xsub - ysub, m - t * k)
                wout = (2 * wsub - 1 + b1 * k) * upper + (2 * wsub + b1 * k) * (
                    1 - upper
                )
                xout = (m + 1 - xsub) * upper + (xsub - m + t * k - 1) * (1 - upper)
                yout = (t * k + 1 - ysub) * upper + ysub * (1 - upper)
                out = _pack_wxy(wout, xout, yout, m, n)
            else:
                out = invalid
        else:
            a3 = r - rm1 - rm2
            if b2 % 2 == 1:
                t1 = n // (2 * k)
                t3 = t % 2
                if t3 == 1:
                    m1 = m - t1 * 2 * k
                    rm3 = (m + m1 + 1) * t1
                    if ell == 0:
                        rm3 = rm3 + m1
                    else:
                        rm3 = rm3 + pl.max(m1, 2 * m1 - 2 * k + 1)
                    if a3 >= 1 and a3 <= rm3:
                        single = _causal_single(k, m, n, j, a3)
                        w, x, y = _unpack_wxy(single, m, n)
                        if w != -1:
                            out = _pack_wxy(b, x, y, m, n)
                        else:
                            out = invalid
                    else:
                        out = _causal_tail_packed(
                            k, m, n, b1, b2 - 1, j, a3 - rm3, t, ell, delta
                        )
                else:
                    rm3 = (2 * m - t * k + 1) * t // 2
                    if a3 >= 1 and a3 <= rm3:
                        single = _causal_single(k, m, t * k, j, a3)
                        w, x, y = _unpack_wxy(single, m, t * k)
                        if w != -1:
                            out = _pack_wxy(b, x, y, m, n)
                        else:
                            out = invalid
                    else:
                        out = _causal_tail_packed(
                            k, m, n, b1, b2, j, a3 - rm3, t, ell, delta
                        )
            else:
                out = _causal_tail_packed(k, m, n, b1, b2, j, a3, t, ell, delta)
    return out


def _gqa_causal_tail_packed(k, m, n, b1, b2, j, a4, t, ell, delta, g):
    """GQA causal remainder with one typed return slot for PyPTO."""
    invalid = _pack_wxy(-1, 0, 0, m, n)
    out = invalid
    n1_id = _nz(a4 % g, g)
    a4 = _ceil(a4, g)
    p = _ceil(ell, 2)
    ell1 = ell + 1 - (ell % 2)
    block = (b2 * p) // k
    res0 = (b2 * p) % k
    den = ell1 + 2 * delta
    if a4 > block * den and res0 <= k // 2:
        offs = a4 - block * den
        if j >= 1 and j <= res0:
            limit = (res0 - j) // b2 + _ceil(ell1, 2) + delta
            if offs <= limit:
                w = _nz((k * ((a4 - 1) // den) + j) % b2, b2)
                y = p - (res0 - j) // b2
                x = y + offs - 1
                if y >= 1 and y <= ell and y <= x and x <= (ell + delta):
                    out = _pack_wxy(
                        (w - 1) * g + n1_id + b1 * k * g, x + t * k, y + t * k, m, n
                    )
                else:
                    out = invalid
            else:
                out = invalid
        elif k - res0 + 1 <= j and j <= k:
            idx = j - (k - res0 + 1)
            limit = (ell1 - 1) // 2 - idx // b2 + delta
            if offs <= limit:
                w = _nz((k * ((a4 - 1) // den) + k + 1 - j) % b2, b2)
                y = p + 1 + idx // b2
                x = y + offs - 1
                if y >= 1 and y <= ell and y <= x and x <= (ell + delta):
                    out = _pack_wxy(
                        (w - 1) * g + n1_id + b1 * k * g, x + t * k, y + t * k, m, n
                    )
                else:
                    out = invalid
            else:
                out = invalid
        else:
            out = invalid
    else:
        w = _nz((k * ((a4 - 1) // den) + j) % b2, b2)
        gtail = _ceil(k * ((a4 - 1) // den) + j, b2)
        if gtail >= 1 and gtail <= p:
            a5 = _nz(a4 % den, den)
            odd = gtail % 2
            y_far = ell + 1 + (ell % 2) - gtail
            odd_near = _le(a5, ell - gtail + 1 + delta)
            x_odd_near = gtail + a5 - 1
            x_odd_far = 2 * ell + 2 * delta + 2 - gtail - a5
            x_odd = x_odd_near * odd_near + x_odd_far * (1 - odd_near)
            y_odd = gtail * odd_near + y_far * (1 - odd_near)
            even_near = _le(gtail + 1 + delta - (ell % 2), a5)
            x_even_near = gtail + ell + 2 * delta + 1 - (ell % 2) - a5
            x_even_far = a5 + ell - gtail + (ell % 2)
            x_even = x_even_near * even_near + x_even_far * (1 - even_near)
            y_even = gtail * even_near + y_far * (1 - even_near)
            x0 = x_odd * odd + x_even * (1 - odd)
            y0 = y_odd * odd + y_even * (1 - odd)
            if y0 >= 1 and y0 <= ell and y0 <= x0 and x0 <= ell + delta:
                out = _pack_wxy(
                    (w - 1) * g + n1_id + b1 * k * g, x0 + t * k, y0 + t * k, m, n
                )
            else:
                out = invalid
        else:
            out = invalid
    return out


def cal_gqa_causal(k, m, n, b, j, r, g):
    invalid = _pack_wxy(-1, 0, 0, m, n)
    out = invalid
    b1 = b // k
    b2 = b % k
    delta = m - n
    size_tri = n * (m + delta + 1) // 2
    size_g = size_tri * g
    rm1 = b1 * size_g
    if r <= rm1:
        a_group = _nz(r % size_g, size_g)
        n1_id = _ceil(a_group, size_tri)
        a_tri = _nz(r % size_tri, size_tri)
        b_id = k * (_ceil(r, size_g) - 1) + j
        n1 = n // 2 * 2
        leng = 2 * m - n1 + 1
        rm_local = (n1 * leng) // 2
        in_main = _le(a_tri, rm_local)
        y_main = _ceil(a_tri, leng)
        r1 = _nz(a_tri % leng, leng)
        x_main = r1 + y_main - 1
        reflect = _lt(m, x_main)
        x_main = x_main * (1 - reflect) + (2 * m + 1 - x_main) * reflect
        y_main = y_main * (1 - reflect) + (n1 + 1 - y_main) * reflect
        y = y_main * in_main + n * (1 - in_main)
        x = x_main * in_main + (a_tri - rm_local - 1 + n) * (1 - in_main)
        b_id = ((b_id - 1) // k) * k + ((y - 1 + (b_id - 1)) % k) + 1
        out = _pack_wxy((b_id - 1) * g + n1_id, x, y, m, n)
    else:
        t = n // k
        ell = n % k
        a2 = r - rm1
        half = b2 // 2
        rm2 = (2 * m - t * k + 1) * t * half * g
        if a2 >= 1 and a2 <= rm2:
            wsub, xsub, ysub = cal_gqa_dense(
                k, 2 * m - t * k + 1, t * k, half, j, a2, g
            )
            max_x = 2 * m - t * k + 1
            if (
                xsub >= 1
                and xsub <= max_x
                and ysub >= 1
                and ysub <= t * k
                and wsub >= 1
                and wsub <= half * g
            ):
                b_id = _ceil(wsub, g)
                n1_id = _nz(wsub % g, g)
                upper = _le(xsub - ysub, m - t * k)
                b_id = 2 * b_id - upper
                x_upper = m + 1 - xsub
                y_upper = t * k + 1 - ysub
                x_lower = xsub - m + t * k - 1
                x = x_upper * upper + x_lower * (1 - upper)
                y = y_upper * upper + ysub * (1 - upper)
                out = _pack_wxy(b1 * k * g + (b_id - 1) * g + n1_id, x, y, m, n)
            else:
                out = invalid
        else:
            a3 = r - rm1 - rm2
            if b2 % 2 == 1:
                t1 = n // (2 * k)
                t3 = t % 2
                if t3 == 1:
                    m1 = m - t1 * 2 * k
                    rm3 = (m + m1 + 1) * t1
                    if ell == 0:
                        rm3 = rm3 + m1
                    else:
                        rm3 = rm3 + pl.max(m1, 2 * m1 - 2 * k + 1)
                    if a3 >= 1 and a3 <= rm3 * g:
                        n1_id = _ceil(a3, rm3)
                        a3r = _nz(a3 % rm3, rm3)
                        single = _causal_single(k, m, n, j, a3r)
                        w, x, y = _unpack_wxy(single, m, n)
                        if w != -1:
                            out = _pack_wxy((b - 1) * g + n1_id, x, y, m, n)
                        else:
                            out = invalid
                    else:
                        out = _gqa_causal_tail_packed(
                            k, m, n, b1, b2 - 1, j, a3 - rm3 * g, t, ell, delta, g
                        )
                else:
                    rm3 = (2 * m - t * k + 1) * t // 2
                    if a3 >= 1 and a3 <= rm3 * g:
                        n1_id = _ceil(a3, rm3)
                        a3r = _nz(a3 % rm3, rm3)
                        single = _causal_single(k, m, t * k, j, a3r)
                        w, x, y = _unpack_wxy(single, m, t * k)
                        if w != -1:
                            out = _pack_wxy((b - 1) * g + n1_id, x, y, m, n)
                        else:
                            out = invalid
                    else:
                        out = _gqa_causal_tail_packed(
                            k, m, n, b1, b2, j, a3 - rm3 * g, t, ell, delta, g
                        )
            else:
                out = _gqa_causal_tail_packed(k, m, n, b1, b2, j, a3, t, ell, delta, g)
    return out


def band_pq(s1_outer, s2_outer, s1_token, s2_token):
    """token 窗口 → band 映射器的 (m, n, p, q, moff, noff)。

    只有稀疏档（mask 3/4）走 band，而稀疏档一律在 256x256 的方格网格上
    分核（见 :func:`_map_n`），所以 p/q 的分母都是合并后的 CUBE_BASEM。
    """
    m = s1_outer
    n = s2_outer
    p = _ceil_tz(s1_token, CUBE_BASEM) + 1
    q = _ceil_tz(s2_token, CUBE_BASEM) + 1
    if p > m:
        p = m
    if q > n:
        q = n
    out_m = m
    out_n = n
    out_p = p
    out_q = q
    moff = 0
    noff = 0
    if p < 0:
        out_n = n + p
        out_p = 1
        out_q = p + q
        noff = -p
    elif q < 0:
        out_m = m + q
        out_p = p + q
        out_q = 1
        moff = -q
    return out_m, out_n, out_p, out_q, moff, noff


def _gen_band(k, m, n, p, q, b):
    b1 = b // k
    b2 = b % k
    if p + q > m:
        l1 = m - p
        l2 = p + q - m
        l3 = pl.min(m - 1, n - q)
        nseg = l1 + l2 + l3
        r1 = (p + m - 1) * l1 // 2
        r2 = m * l2
        r3 = (2 * m - 1 - l3) * l3 // 2
        rm = r1 + r2 + r3
        rmb = b1 * rm
        rm2 = m * _ceil(n * b, pl.min(k, b * m))
    else:
        l1 = q - 1
        l2 = pl.min(n - q + 1, m + 2 - p - q)
        l3 = pl.max(0, pl.min(p + n - m - 1, p + q - 2))
        nseg = l1 + l2 + l3
        r1 = (2 * p - 2 + q) * l1 // 2
        r2 = (p + q - 1) * l2
        r3 = (p + q - 2) * l3 - (l3 * (l3 - 1)) // 2
        rm = r1 + r2 + r3
        rmb = b1 * rm
        rm2 = _ceil(n * b, k) * (p + q - 1)
    return k, m, n, p, q, b, b1, b2, l1, l2, l3, nseg, r1, r2, r3, rm, rmb, rm2


def _gen_gqa_band(k, m, n, p, q, b, g):
    b1 = b // k
    b2 = b % k
    r1 = 0
    r2 = 0
    if p + q > m:
        l1 = m - p
        l2 = p + q - m
        l3 = pl.min(m - 1, n - q)
        n = l1 + l2 + l3
        r1 = (p + m - 1) * l1 // 2
        r2 = m * l2
    else:
        l1 = q - 1
        l2 = pl.min(n - q + 1, m + 2 - p - q)
        l3 = pl.max(0, pl.min(p + n - m - 1, p + q - 2))
        if l3 == 0:
            m = p + q + l2 - 2
        n = l1 + l2 + l3
    rm = m * n - (m - p) * (m - p + 1) // 2 - (n - q) * (n - q + 1) // 2
    rmb = b1 * rm * g
    if p + q > m:
        if p + q <= n:
            n1 = p + q - 1
            rm2 = m * pl.max(pl.max(_ceil(b2 * n1 * g, k), _ceil(n1, m)), g)
        else:
            rm2 = m * pl.max(pl.max(_ceil(b2 * n * g, k), _ceil(n, m)), g)
    else:
        if n > m:
            r1 = (p + q - 1) * pl.max(
                pl.max(_ceil(b2 * n * g, k), _ceil(n, p + q - 1)), g
            )
            r2 = m * pl.max(
                pl.max(_ceil(b2 * (p + q - 1) * g, k), _ceil(p + q - 1, m)), g
            )
            rm2 = pl.min(r1, r2)
        else:
            m1 = p + q - 1
            rm2 = m1 * pl.max(pl.max(_ceil(b2 * n * g, k), _ceil(n, m1)), g)
    return k, m, n, p, q, b, g, b1, b2, l1, l2, l3, rm, rmb, r1, r2, rm2


def _pos_whole_batch(m, n, p, q, a):
    out = _pack_wxy(-1, 0, 0, m, n)
    if p + q > m:
        l1 = m - p
        l2 = p + q - m
        l3 = pl.min(m - 1, n - q)
        r1 = (p + m - 1) * l1 // 2
        r2 = m * l2
        if a <= r1:
            l11 = l1 // 2 * 2
            leng = 2 * p + l11 - 1
            local_r = l11 * leng // 2
            if a <= local_r:
                y0 = _ceil(a, leng)
                r1a = _nz(a % leng, leng)
                x0 = p + y0 - r1a
                reflect = _lt(x0, 1)
                y = y0 * (1 - reflect) + (l11 + 1 - y0) * reflect
                x = x0 * (1 - reflect) + (1 - x0) * reflect
                out = _pack_wxy(0, x, y, m, n)
            else:
                out = _pack_wxy(0, a - local_r, l1, m, n)
        elif a <= r1 + r2 and m != 0:
            a2 = a - r1
            y0 = _ceil(a2, m)
            x = _nz(a2 % m, m)
            out = _pack_wxy(0, x, y0 + l1, m, n)
        else:
            a3 = a - r1 - r2
            l31 = l3 // 2 * 2
            leng = 2 * m - l31 - 1
            local_r = l31 * leng // 2
            if a3 <= local_r:
                y0 = _ceil(a3, leng)
                r1a = _nz(a3 % leng, leng)
                x0 = y0 + r1a
                reflect = _lt(m, x0)
                y1 = y0 * (1 - reflect) + (l31 + 1 - y0) * reflect
                x = x0 * (1 - reflect) + (x0 - m + y1) * reflect
                out = _pack_wxy(0, x, y1 + l1 + l2, m, n)
            else:
                out = _pack_wxy(0, a3 - local_r + l3, l3 + l1 + l2, m, n)
    else:
        l1 = q - 1
        l2 = pl.min(n - q + 1, m + 2 - p - q)
        l3 = pl.max(0, pl.min(p + n - m - 1, p + q - 2))
        r1 = (2 * p - 2 + q) * l1 // 2
        r2 = (p + q - 1) * l2
        if a <= r1:
            l11 = l1 // 2 * 2
            leng = 2 * p + l11 - 1
            local_r = l11 * leng // 2
            if a <= local_r:
                y0 = _ceil(a, leng)
                r1a = _nz(a % leng, leng)
                x0 = p + y0 - r1a
                reflect = _lt(x0, 1)
                y = y0 * (1 - reflect) + (l11 + 1 - y0) * reflect
                x = (p + y0 - x0) * (1 - reflect) + (1 - x0) * reflect
                out = _pack_wxy(0, x, y, m, n)
            else:
                out = _pack_wxy(0, a - local_r, l1, m, n)
        elif a <= r1 + r2:
            a2 = a - r1
            seg = p + q - 1
            y0 = _ceil(a2, seg)
            x = _nz(a2 % seg, seg) + y0 - 1
            out = _pack_wxy(0, x, y0 + l1, m, n)
        else:
            a3 = a - r1 - r2
            l31 = l3 // 2 * 2
            seg = p + q - 1
            leng = 2 * (p + q) - l31 - 3
            local_r = l31 * leng // 2
            if a3 <= local_r:
                y0 = _ceil(a3, leng)
                r1a = _nz(a3 % leng, leng)
                x0 = y0 + r1a + m - seg
                reflect = _lt(m, x0)
                y1 = y0 * (1 - reflect) + (l31 + 1 - y0) * reflect
                x = x0 * (1 - reflect) + (x0 - seg + y1) * reflect
                out = _pack_wxy(0, x, y1 + l1 + l2, m, n)
            else:
                out = _pack_wxy(0, a3 - local_r + l3 + m - seg, l3 + l1 + l2, m, n)
    return out


def _pack_band_rotated(w, x, y, b1, k, m, n):
    """Pack one full-batch band coordinate without an x/y phi merge."""
    wout = ((w - 1) % b1) * k + (w - 1) // b1 + 1
    wout = ((wout - 1) // k) * k + ((y - 1 + (wout - 1)) % k) + 1
    return _pack_wxy(wout, x, y, m, n)


def cal_band(k, m, n, p, q, b, j, r):
    _k, m0, n0, p0, q0, _b, b1, b2, l1, l2, l3, nseg, r1, r2, _r3, rm, rmb, _rm2 = (
        _gen_band(k, m, n, p, q, b)
    )
    invalid = _pack_wxy(-1, 0, 0, m, n)
    out = invalid
    if p + q > m:
        if r <= rmb:
            a = _nz(r % rm, rm)
            w = _ceil(r, rm) + b1 * (j - 1)
            if a <= r1:
                l11 = l1 // 2 * 2
                leng = 2 * p + l11 - 1
                local_r = l11 * leng // 2
                if a <= local_r:
                    y0 = _ceil(a, leng)
                    r1a = _nz(a % leng, leng)
                    x0 = p + y0 - r1a
                    reflect = _lt(x0, 1)
                    y = y0 * (1 - reflect) + (l11 + 1 - y0) * reflect
                    x = x0 * (1 - reflect) + (1 - x0) * reflect
                    out = _pack_band_rotated(w, x, y, b1, k, m, n)
                else:
                    out = _pack_band_rotated(w, a - local_r, l1, b1, k, m, n)
            elif a <= r1 + r2:
                a2 = a - r1
                y = _ceil(a2, m) + l1
                x = _nz(a2 % m, m)
                out = _pack_band_rotated(w, x, y, b1, k, m, n)
            else:
                a3 = a - r1 - r2
                l31 = l3 // 2 * 2
                leng = 2 * m - l31 - 1
                local_r = l31 * leng // 2
                if a3 <= local_r:
                    y0 = _ceil(a3, leng)
                    r1a = _nz(a3 % leng, leng)
                    x0 = y0 + r1a
                    reflect = _lt(m, x0)
                    y = (y0 * (1 - reflect) + (l31 + 1 - y0) * reflect) + l1 + l2
                    x = x0 * (1 - reflect) + (2 * m + 1 - x0) * reflect
                    out = _pack_band_rotated(w, x, y, b1, k, m, n)
                else:
                    out = _pack_band_rotated(
                        w, m - a3 + local_r + 1, l3 + l1 + l2, b1, k, m, n
                    )
        else:
            w, x, y = cal_dense(k, m, n, b2, j, r - rmb)
            if w != -1:
                if y <= m - p and x >= p + y:
                    out = invalid
                elif y > l1 + l2 and x <= y - l1 - l2:
                    out = invalid
                elif (
                    w > 0 and w < b2 + 1 and x > 0 and x < m + 1 and y > 0 and y < n + 1
                ):
                    out = _pack_wxy(b1 * k + w, x, y, m, n)
    else:
        mm = m
        if l3 == 0:
            mm = p + q + l2 - 2
        if r <= rmb:
            a = _nz(r % rm, rm)
            w = _ceil(r, rm) + b1 * (j - 1)
            if a <= r1:
                l11 = l1 // 2 * 2
                leng = 2 * p + l11 - 1
                local_r = l11 * leng // 2
                if a <= local_r:
                    y0 = _ceil(a, leng)
                    r1a = _nz(a % leng, leng)
                    x0 = p + y0 - r1a
                    reflect = _lt(x0, 1)
                    y = y0 * (1 - reflect) + (l11 + 1 - y0) * reflect
                    x = x0 * (1 - reflect) + (1 - x0) * reflect
                    out = _pack_wxy(w, x, y, m, n)
                else:
                    out = _pack_wxy(w, a - local_r, l1, m, n)
            elif a <= r1 + r2:
                a2 = a - r1
                seg = p + q - 1
                y0 = _ceil(a2, seg)
                x = _nz(a2 % seg, seg) + y0 - 1
                out = _pack_wxy(w, x, y0 + l1, m, n)
            else:
                a3 = a - r1 - r2
                l31 = l3 // 2 * 2
                leng = 2 * (p + q) - l31 - 3
                local_r = l31 * leng // 2
                if a3 <= local_r:
                    y0 = _ceil(a3, leng)
                    r1a = _nz(a3 % leng, leng)
                    x0 = y0 + r1a + 1 + mm - (p + q)
                    reflect = _lt(mm, x0)
                    y = (y0 * (1 - reflect) + (l31 + 1 - y0) * reflect) + l1 + l2
                    x = x0 * (1 - reflect) + (2 * mm + 1 - x0) * reflect
                    out = _pack_wxy(w, x, y, m, n)
                else:
                    out = _pack_wxy(w, mm - a3 + local_r + 1, l3 + l1 + l2, m, n)
        elif b2 != 0:
            a = r - rmb
            seg = p + q - 1
            a1 = _ceil(a, seg)
            a2 = _nz(a % seg, seg)
            if l3 == 0 or nseg - m < 1:
                idx = (a1 - 1) * k + j
                w = _ceil(idx, nseg)
                y = _nz(idx % nseg, nseg)
                x = y + a2 - q
                if x >= 1 and x <= m:
                    out = _pack_wxy(w + b1 * k, x, y, m, n)
            else:
                y = (a1 - 1) * k + j
                x = y + a2 - q
                if x < 1:
                    out = _pack_wxy(b, x + m, y + m, m, n)
                else:
                    w = _ceil(x, m)
                    x = _nz(x % m, m)
                    y = x + q - a2
                    if w == b2 and y > m:
                        out = invalid
                    elif y >= 1 and y <= n:
                        out = _pack_wxy(w + b1 * k, x, y, m, n)
    return out


def _pack_gqa_band_symmetric(w, x, y, j, m, n, q, l3, base_m, base_n):
    even = 1 - (j % 2)
    yflip = n + 1 - y
    near = _le(yflip, q)
    xinc = x + 1
    xnear = xinc - m * _lt(m, xinc)
    xfar = l3 + yflip + x - n
    xflip = xnear * near + xfar * (1 - near)
    xout = x * (1 - even) + xflip * even
    yout = y * (1 - even) + yflip * even
    return _pack_wxy(w, xout, yout, base_m, base_n)


def _pack_gqa_band_first_segment(w, a, l1, p, j, m, n, q, l3, base_m, base_n):
    l11 = l1 // 2 * 2
    leng = 2 * p + l11 - 1
    local_r = l11 * leng // 2
    if a <= local_r:
        y0 = _ceil(a, leng)
        r1a = _nz(a % leng, leng)
        x0 = p + y0 - r1a
        reflect = _lt(x0, 1)
        y = y0 * (1 - reflect) + (l11 + 1 - y0) * reflect
        x = (p + y0 - x0) * (1 - reflect) + (1 - x0) * reflect
        out = _pack_gqa_band_symmetric(w, x, y, j, m, n, q, l3, base_m, base_n)
    else:
        out = _pack_gqa_band_symmetric(
            w, a - local_r, l1, j, m, n, q, l3, base_m, base_n
        )
    return out


def _pack_gqa_band_symmetric_tail(
    k, m, n, p, q, l1, l3, n1, b1, b_id, j, a, r1, r2, odd, base_m, base_n
):
    wbase = b1 * k * n1 + (b_id - 1) * n1
    out = _pack_wxy(-1, 0, 0, base_m, base_n)
    if a <= r1 * n1:
        if odd == 1:
            n1_id = _ceil(a - p * n1, r1 - p)
            apos = _nz((a - p * n1) % (r1 - p), r1 - p) + p
            out = _pack_gqa_band_first_segment(
                wbase + n1_id, apos, l1, p, j, m, n, q, l3, base_m, base_n
            )
        else:
            n1_id = _ceil(a, r1)
            apos = _nz(a % r1, r1)
            out = _pack_gqa_band_first_segment(
                wbase + n1_id, apos, l1, p, j, m, n, q, l3, base_m, base_n
            )
    elif a <= (r1 + r2 // 2) * n1:
        a2 = a - r1 * n1
        r_local = r2 // 2
        n1_id = _ceil(a2, r_local)
        apos = _nz(a2 % r_local, r_local)
        y = _ceil(apos, m) + l1
        x = _nz(apos % m, m)
        out = _pack_gqa_band_symmetric(
            wbase + n1_id, x, y, j, m, n, q, l3, base_m, base_n
        )
    return out


def cal_gqa_band(k, m, n, p, q, b, g, j, r):
    base_m = m
    base_n = n
    k, m, n, p, q, b, n1, b1, b2, l1, l2, l3, rm, rm1, r1, r2, _rm2 = _gen_gqa_band(
        k, m, n, p, q, b, g
    )
    invalid = _pack_wxy(-1, 0, 0, base_m, base_n)
    rm_g = rm * n1
    if r <= rm1:
        a = _nz(r % rm_g, rm_g)
        n1_id = _ceil(a, rm)
        a = _nz(a % rm, rm)
        b_id = k * (_ceil(r, rm_g) - 1) + j
        pos = _pos_whole_batch(m, n, p, q, a)
        _w0, x, y = _unpack_wxy(pos, m, n)
        b_id = ((b_id - 1) // k) * k + ((y - 1 + (b_id - 1)) % k) + 1
        out = _pack_wxy((b_id - 1) * n1 + n1_id, x, y, base_m, base_n)
    else:
        out = invalid
        a = r - rm1
        if b2 != 0:
            if p + q > m:
                if 2 * b2 == k and l1 == l3 and m > 1 and l1 > 0:
                    b_id = (j + 1) // 2
                    wbase = b1 * k * n1 + (b_id - 1) * n1
                    if l2 % 2 == 1:
                        r0 = pl.max(2 * p, m)
                        if a <= r0 * n1:
                            n1_id = _ceil(a, r0)
                            a0 = _nz(a % r0, r0)
                            if j % 2 == 1:
                                if n >= 3:
                                    if a0 <= p:
                                        out = _pack_wxy(
                                            wbase + n1_id, a0, 1, base_m, base_n
                                        )
                                    elif p < a0 and a0 <= 2 * p:
                                        out = _pack_wxy(
                                            wbase + n1_id,
                                            l3 + a0 - p,
                                            n,
                                            base_m,
                                            base_n,
                                        )
                            else:
                                y = (n + 1) // 2
                                if a0 <= p:
                                    out = _pack_wxy(
                                        wbase + n1_id, a0 + m - p, y, base_m, base_n
                                    )
                                else:
                                    x = a0 - p
                                    if x <= m - p:
                                        out = _pack_wxy(
                                            wbase + n1_id, x, y, base_m, base_n
                                        )
                        else:
                            out = _pack_gqa_band_symmetric_tail(
                                k,
                                m,
                                n,
                                p,
                                q,
                                l1,
                                l3,
                                n1,
                                b1,
                                b_id,
                                j,
                                a - (r0 - p) * n1,
                                r1,
                                r2 - m,
                                1,
                                base_m,
                                base_n,
                            )
                    else:
                        out = _pack_gqa_band_symmetric_tail(
                            k,
                            m,
                            n,
                            p,
                            q,
                            l1,
                            l3,
                            n1,
                            b1,
                            b_id,
                            j,
                            a,
                            r1,
                            r2,
                            0,
                            base_m,
                            base_n,
                        )
                elif p + q <= n:
                    w, x, y = cal_gqa_dense(k, m, p + q - 1, b2, j, a, n1)
                    if w != -1:
                        if x - p + 1 <= y and y <= x + q - 1:
                            out = _pack_wxy(b1 * k * n1 + w, x, y, base_m, base_n)
                        elif (
                            y < x - p + 1 and 1 <= y + p + q - 1 and y + p + q - 1 <= n
                        ):
                            out = _pack_wxy(
                                b1 * k * n1 + w, x, y + p + q - 1, base_m, base_n
                            )
                else:
                    w, x, y = cal_gqa_dense(k, m, n, b2, j, a, n1)
                    if w != -1 and x - p + 1 <= y and y <= x + q - 1:
                        out = _pack_wxy(b1 * k * n1 + w, x, y, base_m, base_n)
            elif n > m:
                if r2 <= r1:
                    w, x, y = cal_gqa_dense(k, m, p + q - 1, b2, j, a, n1)
                    if w != -1:
                        if y - q + 1 <= x and x <= p + y - 1:
                            out = _pack_wxy(b1 * k * n1 + w, x, y, base_m, base_n)
                        else:
                            y2 = _ceil(x - (p + y - 1), p + q - 1) * (p + q - 1) + y
                            if 1 <= y2 and y2 <= n:
                                out = _pack_wxy(b1 * k * n1 + w, x, y2, base_m, base_n)
                else:
                    w, x, y = cal_gqa_dense_no_tune(k, p + q - 1, n, b2, j, a, n1)
                    if w != -1:
                        x2 = x + y - q
                        if 1 <= x2 and x2 <= m:
                            out = _pack_wxy(b1 * k * n1 + w, x2, y, base_m, base_n)
            else:
                w, x, y = cal_gqa_dense(k, p + q - 1, n, b2, j, a, n1)
                if w != -1:
                    if x - p + 1 <= y and y <= x + q - 1:
                        out = _pack_wxy(b1 * k * n1 + w, x, y, base_m, base_n)
                    else:
                        x2 = _ceil(y - (q + x - 1), p + q - 1) * (p + q - 1) + x
                        if 1 <= x2 and x2 <= m:
                            out = _pack_wxy(b1 * k * n1 + w, x2, y, base_m, base_n)
    return out


def _map_n(constInfo):
    """分核网格的 s2 列数。

    任务块是 256x128，而 AscendC 的确定性稀疏闭式（CalCausalIndex /
    CalBandIndex）按方块的「对角 / 窗口」定义，所以稀疏档先把两个相邻的
    128 列合并成一个 256 列方格再套公式，物理轮数再乘 2 展开回 128 列
    （对应老 arch92 的 TransTilingSplitMode<2> / TransDeterRound<2> 与
    deterMaxRound *= 2）。dense 档与块朝向无关，直接用原始列数。
    """
    if mask_mode == 0:
        return constInfo.s2Outer
    return (constInfo.s2Outer + 1) // 2


def _use_band(constInfo):
    """mask 3 只有 S1==S2 是标准三角档；其余（含 S1!=S2 的右下 causal）走 band。

    与老 arch92 host 的 GetDeterSparseTilingKey 判据一致：RIGHT_DOWN_CAUSAL
    只在 S1S2 等长时选 DETER_CAUSAL，否则按 band 处理。
    """
    if mask_mode != 3:
        return 1
    return 1 - _in_range(constInfo.s1Size, constInfo.s2Size, constInfo.s2Size)


def _split_round(roundId, r_max):
    """方格轮次 → (方格内轮号, 是否落在偶数列)。对应 TransDeterRound<2>。"""
    use_even = 0
    r = roundId
    if roundId >= r_max:
        r = roundId - r_max
        use_even = 1
    return r, use_even


# ==================================================================
#  TND 非等长（变长）确定性
# ==================================================================
# AscendC arch92 的 TND 确定性用 CalTNDDense/Causal/GQACausal/Band/GQABandIndex
# 把 (core, round) 映射到按实际 batch 长度裁剪后的块，再用 IsValidDeterForTnd
# 收边。deterPrefix0/1/2、deterMaxRound、coreDivide 全部来自 metadata（见
# _ctnd_* 的 plan 读取）；这里只保留逐 batch 有效长度的公共入口 _tnd_len。
def _tnd_len(constInfo, batch, cuq, cuk, usedq, usedk):
    """逐 batch 有效 Q/KV 长度；cu 仍描述物理 token 起点。"""
    q0 = pl.astype(pl.getval(cuq, batch), pl.DT_INT64)
    q1 = pl.astype(pl.getval(cuq, batch + 1), pl.DT_INT64)
    k0 = pl.astype(pl.getval(cuk, batch), pl.DT_INT64)
    k1 = pl.astype(pl.getval(cuk, batch + 1), pl.DT_INT64)
    sq = pl.max(q1 - q0, 0)
    sk = pl.max(k1 - k0, 0)
    if constInfo.sequsedQOptional == 1:
        sq = pl.astype(pl.getval(usedq, batch), pl.DT_INT64)
    if constInfo.sequsedKvOptional == 1:
        sk = pl.astype(pl.getval(usedk, batch), pl.DT_INT64)
    return sq, sk


# ------------------------------------------------------------------
#  AscendC arch92 CalTNDDenseIndex 逐位移植（dense TND）
# ------------------------------------------------------------------
# host 的 deterPrefix0 / deterMaxRound 在核上用 cu_seqlens 现算：
#   prefix0[b] = Σ_{i<b} ceil(sq_i/256)*ceil(sk_i/128)
#   deterMaxRound = max(ceil(prefix0[B]*n1/k), mMax*g, nMax)
# 再按 deter_david.h 的 core-major ID + gcd 置换把 (core, round) 映射到块。
def _ctnd_absceil(a, b):
    bb = pl.max(b, 1)
    neg = 1 - pl.min(pl.max(a + 1, 0), 1)
    pos_v = _ceil_tz(a, bb)
    neg_v = -_ceil_tz(-a, bb)
    return pos_v * (1 - neg) + neg_v * neg


def _ctnd_whole(am, an, p, q):
    em = pl.min(pl.max(am, 0), 1) * pl.min(pl.max(an, 0), 1)
    val = am * an - (am - p) * (am - p + 1) // 2 - (an - q) * (an - q + 1) // 2
    return val * em


def _ctnd_upd_mnpq(sq, sk, calcS1, calcS2, is_dense):
    """AscendC UpdateMNPQ；返回 unfolded(am,an) 与 folded(fm,fn)。"""
    m = _ceil_tz(sq, CUBE_BASEM)
    n = _ceil_tz(sk, CUBE_BASEM)
    p = pl.astype(0, pl.DT_INT64)
    q = pl.astype(0, pl.DT_INT64)
    mo = pl.astype(0, pl.DT_INT64)
    no = pl.astype(0, pl.DT_INT64)
    am = pl.astype(0, pl.DT_INT64)
    an = pl.astype(0, pl.DT_INT64)
    if m <= 0 or n <= 0:
        am = pl.astype(0, pl.DT_INT64)
        an = pl.astype(0, pl.DT_INT64)
    else:
        p = pl.min(_ceil_tz(calcS1, CUBE_BASEM) + 1, m)
        q = pl.min(_ceil_tz(calcS2, CUBE_BASEM) + 1, n)
        if p <= 0:
            no = -p
            n = n + p
            q = p + q
            p = pl.astype(1, pl.DT_INT64)
        elif q <= 0:
            mo = -q
            m = m + q
            p = p + q
            q = pl.astype(1, pl.DT_INT64)
        if m <= 0 or n <= 0:
            am = pl.astype(0, pl.DT_INT64)
            an = pl.astype(0, pl.DT_INT64)
            p = pl.astype(0, pl.DT_INT64)
            q = pl.astype(0, pl.DT_INT64)
            mo = pl.astype(0, pl.DT_INT64)
            no = pl.astype(0, pl.DT_INT64)
        elif p + q <= m:
            l1 = q - 1
            l2 = pl.min(n - q + 1, m + 2 - p - q)
            l3 = pl.max(0, pl.min(p + n - m - 1, p + q - 2))
            zero = pl.min(pl.max(1 - l3, 0), 1)
            am = (p + q + l2 - 2) * zero + m * (1 - zero)
            an = l1 + l2 + l3
        else:
            am = m
            an = pl.min(m - 1 + q, n)
    fm = am
    fn = an
    if is_dense:
        if p + q <= am:
            if an > am:
                fn = p + q - 1
            else:
                fm = p + q - 1
        else:
            if p + q <= an:
                fn = p + q - 1
    return am, an, p, q, mo, no, fm, fn


def _ctnd_geom(constInfo, b, kind, flag, cuq, cuk, usedq, usedk):
    """kind 0=dense, 1/2/3=causal(flag), 4=band；返回置换几何 (m,n)。"""
    sq, sk = _tnd_len(constInfo, b, cuq, cuk, usedq, usedk)
    m = _ceil_tz(sq, CUBE_BASEM)
    if kind == 0:
        n = _ceil_tz(sk, CUBE_BASEN)
        return sq, sk, m, n, 0, 0, 0, 0
    if kind == 4:
        maxD = constInfo.s1Size - constInfo.s2Size
        calcS1 = constInfo.s1Token - maxD + sq - sk
        calcS2 = constInfo.s2Token + maxD - sq + sk
        am, an, p, q, mo, no, fm, fn = _ctnd_upd_mnpq(sq, sk, calcS1, calcS2, 1)
        return sq, sk, fm, fn, p, q, mo, no
    n = pl.min(m, _ceil_tz(sk, CUBE_BASEM))
    if flag == 0:
        vm = 2 * m - n + 1
        vn = n
    elif flag == 1:
        vm = m - (n + 1) // 2 + 1
        vn = n // 2
    else:
        vm = m - n // 2
        vn = (n + 1) // 2
    return sq, sk, vm, vn, 0, 0, 0, 0


def _ctnd_band_whole_geom(constInfo, b, cuq, cuk, usedq, usedk):
    sq, sk = _tnd_len(constInfo, b, cuq, cuk, usedq, usedk)
    maxD = constInfo.s1Size - constInfo.s2Size
    calcS1 = constInfo.s1Token - maxD + sq - sk
    calcS2 = constInfo.s2Token + maxD - sq + sk
    am, an, p, q, mo, no, fm, fn = _ctnd_upd_mnpq(sq, sk, calcS1, calcS2, 0)
    return sq, sk, am, an, p, q, mo, no, _ctnd_whole(am, an, p, q)


def _ctnd_dense_core(
    constInfo, kind, maxRound, n2param, j, r, flag, gparam, cuq, cuk, usedq, usedk
):
    """CalTNDDenseIndex 通用核；返回 (ok,wc,n2i,gi,x,y,m,n,p,q,mo,no,asq,ask)。"""
    n1p = n2param * gparam
    n1ps = pl.max(n1p, 1)
    mr = pl.max(maxRound, 1)
    ID = (j - 1) * mr + r
    B = constInfo.bSize
    w = pl.astype(0, pl.DT_INT64)
    base = pl.astype(0, pl.DT_INT64)
    acc = pl.astype(0, pl.DT_INT64)
    found = pl.astype(0, pl.DT_INT64)
    for b in pl.range(0, B):
        sq, sk, m, n, pm, qm, mo, no = _ctnd_geom(
            constInfo, b, kind, flag, cuq, cuk, usedq, usedk
        )
        nxt = acc + m * n
        inside = _lt(acc * n1ps, ID) * _le(ID, nxt * n1ps)
        take = inside * (1 - found)
        w = w * (1 - take) + pl.astype(b, pl.DT_INT64) * take
        base = base * (1 - take) + acc * take
        found = pl.min(found + take, 1)
        acc = nxt
    sq, sk, m, n, pm, qm, mo, no = _ctnd_geom(
        constInfo, w, kind, flag, cuq, cuk, usedq, usedk
    )
    delta = ID - base * n1ps
    if gparam == 1:
        baseNum = pl.max(m * n, 1)
        mm = m
    else:
        baseNum = pl.max(m * n * gparam, 1)
        mm = m * gparam
    dN = (delta - 1) // baseNum + 1
    dd = (delta - 1) % baseNum + 1
    common = pl.max(_gcd(mm, mr), 1)
    t1 = pl.max(mr // common, 1)
    t2 = mm // common
    x = (dd - 1) % pl.max(mm, 1) + 1
    y = (dd - 1) // pl.max(mm, 1) + 1
    tail = _nz(n % t1, t1)
    adjust = pl.min(pl.max(n - t1, 0), 1) * pl.min(pl.max(n - tail - y + 1, 0), 1)
    adj = _ceil_tz(y, t1)
    dd2 = dd + adj
    over = pl.min(pl.max(dd2 - adj * t2 * mr, 0), 1)
    dd2 = dd2 - t2 * mr * over
    xa = (dd2 - 1) % pl.max(mm, 1) + 1
    ya = (dd2 - 1) // pl.max(mm, 1) + 1
    x = x * (1 - adjust) + xa * adjust
    y = y * (1 - adjust) + ya * adjust
    wc = pl.astype(0, pl.DT_INT64)
    n2i = pl.astype(0, pl.DT_INT64)
    gi = pl.astype(0, pl.DT_INT64)
    if gparam == 1:
        wc = w * n1p + dN
    else:
        n2i = dN
        gi = _ceil_tz(x, pl.max(m, 1))
        x = _nz(x % pl.max(m, 1), pl.max(m, 1))
        wc = w + 1
    ok = found * _in_range(x, 1, m) * _in_range(y, 1, n) * pl.min(pl.max(delta, 0), 1)
    return ok, wc, n2i, gi, x, y, m, n, pm, qm, mo, no, sq, sk


def _ctnd_causal_whole_pack(m, n, a):
    mm = pl.max(m, 1)
    nn = pl.max(n, 1)
    neven = n // 2 * 2
    L = pl.max(2 * m - neven + 1, 1)
    local = neven * L // 2
    yA = _ceil_tz(a, L)
    rr1 = _nz(a % L, L)
    xA = rr1 + yA - 1
    over = pl.min(pl.max(xA - m, 0), 1)
    xA = xA * (1 - over) + (2 * m + 1 - xA) * over
    yA = yA * (1 - over) + (neven + 1 - yA) * over
    xB = a - local - 1 + n
    yB = n
    use = pl.min(pl.max(local - a, 0), 1)
    x = xB * (1 - use) + xA * use
    y = yB * (1 - use) + yA * use
    return _pack_wxy(1, x, y, mm, nn)


def _ctnd_pos_narrow(m, n, p, q, a):
    pp = pl.max(p + q - 1, 1)
    l1 = q - 1
    l2 = pl.min(n - q + 1, m + 2 - p - q)
    l3 = pl.max(0, pl.min(p + n - m - 1, p + q - 2))
    r1 = (2 * p - 2 + q) * l1 // 2
    r2 = (p + q - 1) * l2
    e1 = l1 // 2 * 2
    L1 = pl.max(2 * p + e1 - 1, 1)
    loc1 = e1 * L1 // 2
    y1 = _ceil_tz(a, L1)
    rr = _nz(a % L1, L1)
    xa = p + y1 - rr
    lt = pl.min(pl.max(1 - xa, 0), 1)
    x1 = (1 - xa) * lt + rr * (1 - lt)
    y1 = (e1 + 1 - y1) * lt + y1 * (1 - lt)
    # C++ CalPosWholeBatch 判定 a <= local_round（含等号）走首段
    inl = pl.min(pl.max(loc1 - a + 1, 0), 1)
    x1 = x1 * inl + (a - loc1) * (1 - inl)
    y1 = y1 * inl + l1 * (1 - inl)
    a2 = a - r1
    y2 = _ceil_tz(a2, pp) + l1
    x2 = a2 % pp + (y2 - l1 - 1)
    eq = pl.min(pl.max(1 - (a2 % pp), 0), 1)
    x2 = x2 * (1 - eq) + (pp + y2 - l1 - 1) * eq
    a3 = a - r1 - r2
    e3 = l3 // 2 * 2
    L3 = pl.max(2 * (p + q) - e3 - 3, 1)
    loc3 = e3 * L3 // 2
    y3 = _ceil_tz(a3, L3)
    rr3 = _nz(a3 % L3, L3)
    x3 = y3 + rr3 + 1 + m - (p + q)
    ov = pl.min(pl.max(x3 - m, 0), 1)
    # C++ 先更新 y 再用新 y 修正 x
    ny3 = e3 + 1 - y3
    x3 = x3 * (1 - ov) + (x3 - (p + q - 1) + ny3) * ov
    y3 = y3 * (1 - ov) + ny3 * ov
    inl3 = pl.min(pl.max(loc3 - a3 + 1, 0), 1)
    x3 = x3 * inl3 + (a3 - loc3 + l3 + m - (p + q - 1)) * (1 - inl3)
    y3 = y3 * inl3 + l3 * (1 - inl3)
    y3 = y3 + l1 + l2
    # C++ 判定 a <= R1 走首段（含等号）；a > R1+R2 走三段落（严格大于）
    s1 = pl.min(pl.max(r1 - a + 1, 0), 1)
    s3 = pl.min(pl.max(a - (r1 + r2), 0), 1)
    s2 = 1 - s1 - s3
    x = x1 * s1 + x2 * s2 + x3 * s3
    y = y1 * s1 + y2 * s2 + y3 * s3
    return _pack_wxy(1, x, y, pl.max(m, 1), pl.max(n, 1))


def _ctnd_pos_wide(m, n, p, q, a):
    l1 = m - p
    l2 = p + q - m
    l3 = pl.min(m - 1, n - q)
    r1 = (p + m - 1) * l1 // 2
    r2 = m * l2
    e1 = l1 // 2 * 2
    L1 = pl.max(2 * p + e1 - 1, 1)
    loc1 = e1 * L1 // 2
    y1 = _ceil_tz(a, L1)
    rr = _nz(a % L1, L1)
    xa = p + y1 - rr
    lt = pl.min(pl.max(1 - xa, 0), 1)
    x1 = (1 - xa) * lt + xa * (1 - lt)
    y1 = (e1 + 1 - y1) * lt + y1 * (1 - lt)
    # C++ CalPosWholeBatch 判定 a <= local_round（含等号）走首段
    inl = pl.min(pl.max(loc1 - a + 1, 0), 1)
    x1 = x1 * inl + (a - loc1) * (1 - inl)
    y1 = y1 * inl + l1 * (1 - inl)
    mm = pl.max(m, 1)
    a2 = a - r1
    y2 = _ceil_tz(a2, mm) + l1
    x2 = _nz(a2 % mm, mm)
    a3 = a - r1 - r2
    e3 = l3 // 2 * 2
    L3 = pl.max(2 * m - e3 - 1, 1)
    loc3 = e3 * L3 // 2
    y3 = _ceil_tz(a3, L3)
    rr3 = _nz(a3 % L3, L3)
    x3 = y3 + rr3
    ov = pl.min(pl.max(x3 - m, 0), 1)
    # C++ 先更新 y 再用新 y 修正 x
    ny3 = e3 + 1 - y3
    x3 = x3 * (1 - ov) + (x3 - m + ny3) * ov
    y3 = y3 * (1 - ov) + ny3 * ov
    inl3 = pl.min(pl.max(loc3 - a3 + 1, 0), 1)
    x3 = x3 * inl3 + (a3 - loc3 + l3) * (1 - inl3)
    y3 = y3 * inl3 + l3 * (1 - inl3)
    y3 = y3 + l1 + l2
    # C++ 判定 a <= R1 走首段（含等号）；a > R1+R2 走三段落（严格大于）
    s1 = pl.min(pl.max(r1 - a + 1, 0), 1)
    s3 = pl.min(pl.max(a - (r1 + r2), 0), 1)
    s2 = 1 - s1 - s3
    x = x1 * s1 + x2 * s2 + x3 * s3
    y = y1 * s1 + y2 * s2 + y3 * s3
    return _pack_wxy(1, x, y, pl.max(m, 1), pl.max(n, 1))


def _ctnd_pos_whole_pack(m, n, p, q, a):
    wide = pl.min(pl.max(p + q - m, 0), 1)
    pw = _ctnd_pos_wide(m, n, p, q, a)
    pn = _ctnd_pos_narrow(m, n, p, q, a)
    return pw * wide + pn * (1 - wide)


def _ctnd_unfold(m, n, p, q, x, y):
    valid = pl.astype(1, pl.DT_INT64)
    pp = pl.max(p + q - 1, 1)
    if p + q <= m:
        if n > m:
            cond = _in_range(x, y - q + 1, p + y - 1)
            y = y + (1 - cond) * (_ctnd_absceil(x - (p + y - 1), pp) * pp)
        else:
            cond = _in_range(y, x - p + 1, x + q - 1)
            x = x + (1 - cond) * (_ctnd_absceil(y - (q + x - 1), pp) * pp)
    elif p + q <= n:
        cond = _in_range(y, x - p + 1, x + q - 1)
        below = pl.min(pl.max((x - p + 1) - y, 0), 1) * _le(y + p + q - 1, n)
        y = y + below * (p + q - 1)
        valid = pl.min(valid, cond + below)
    else:
        cond = _in_range(y, x - p + 1, x + q - 1)
        valid = pl.min(valid, cond)
    return x, y, valid


def _ctnd_causal_mha(constInfo, c, k, roundId, rw, r0p, r1, r2, cuq, cuk, usedq, usedk):
    n2 = constInfo.n2Size
    kk = pl.max(k, 1)
    B = constInfo.bSize
    j = c + 1
    N10 = n2 // kk
    N11 = (n2 % kk) // 2
    r = roundId + 1
    ok = pl.astype(0, pl.DT_INT64)
    wc = pl.astype(0, pl.DT_INT64)
    x = pl.astype(0, pl.DT_INT64)
    y = pl.astype(0, pl.DT_INT64)
    m = pl.astype(0, pl.DT_INT64)
    n = pl.astype(0, pl.DT_INT64)
    asq = pl.astype(0, pl.DT_INT64)
    ask = pl.astype(0, pl.DT_INT64)
    if r <= rw:
        a_judge = _ceil_tz(r * 2, pl.max(N10, 1))
        wb = pl.astype(0, pl.DT_INT64)
        p0 = pl.astype(0, pl.DT_INT64)
        sq, sk, vm, vn, _, _, _, _ = _ctnd_geom(
            constInfo, 0, 1, 0, cuq, cuk, usedq, usedk
        )
        p1 = vm * vn
        while (wb + 1) < B and a_judge > p1:
            wb = wb + 1
            p0 = p1
            sq, sk, vm, vn, _, _, _, _ = _ctnd_geom(
                constInfo, wb, 1, 0, cuq, cuk, usedq, usedk
            )
            p1 = p0 + vm * vn
        a = r - (p0 * N10) // 2
        sq, sk, vm, vn, _, _, _, _ = _ctnd_geom(
            constInfo, wb, 1, 0, cuq, cuk, usedq, usedk
        )
        rb = pl.max(vm * vn // 2, 1)
        while a > rb * N10 and wb < B - 1:
            wb = wb + 1
            a = a - rb * N10
            sq, sk, vm, vn, _, _, _, _ = _ctnd_geom(
                constInfo, wb, 1, 0, cuq, cuk, usedq, usedk
            )
            rb = pl.max(vm * vn // 2, 1)
        a0 = _nz(a % rb, rb)
        mbase = _ceil_tz(sq, CUBE_BASEM)
        nbase = pl.min(mbase, _ceil_tz(sk, CUBE_BASEM))
        packed = _ctnd_causal_whole_pack(mbase, nbase, a0)
        _, xx, yy = _unpack_wxy(packed, pl.max(mbase, 1), pl.max(nbase, 1))
        wh = (a - 1) // rb * k + j
        wh = ((wh - 1) // k) * k + ((yy - 1 + (wh - 1)) % k) + 1
        wc = wb * n2 + wh
        x = xx
        y = yy
        m = mbase
        n = nbase
        asq = sq
        ask = sk
        ok = pl.astype(1, pl.DT_INT64)
    elif r <= rw + r0p:
        a = r - rw
        ok0, wc0, n2i, gi, xx, yy, mm, nn, pm, qm, mo0, no0, gq, gk = _ctnd_dense_core(
            constInfo, 1, r0p, N11, j, a, 0, 1, cuq, cuk, usedq, usedk
        )
        b1 = _ceil_tz(wc0, pl.max(N11, 1))
        b2 = _nz(wc0 % pl.max(N11, 1), pl.max(N11, 1))
        # 反变换用原始 s1Outer/s2Outer（deter_david.h CalTNDDenseIndex 在
        # CalVirtualIndex 之前保存的 coordinateInfo.s1Outer/s2Outer，
        # DETER_CUBE_BASEN=256），不能用在 CalVirtualIndex 之后的虚拟 mm/nn。
        mOut = _ceil_tz(gq, CUBE_BASEM)
        nOut = _ceil_tz(gk, CUBE_BASEM)
        cond = _le(mOut - nOut + 1, xx - yy)
        xn = (xx - (mOut - nOut + 1)) * cond + (mOut + 1 - xx) * (1 - cond)
        yn = yy * cond + (nOut + 1 - yy) * (1 - cond)
        b2 = (2 * b2 - 1) * cond + (2 * b2) * (1 - cond)
        wc = (b1 - 1) * n2 + N10 * k + b2
        x = xn
        y = yn
        m = mOut
        n = nOut
        asq = gq
        ask = gk
        ok = ok0
    elif r <= rw + r0p + r1:
        a = r - rw - r0p
        ok0, wc0, n2i, gi, xx, yy, mm, nn, pm, qm, mo0, no0, gq, gk = _ctnd_dense_core(
            constInfo, 2, r1, 1, j, a, 1, 1, cuq, cuk, usedq, usedk
        )
        mOut = _ceil_tz(gq, CUBE_BASEM)
        nOut = _ceil_tz(gk, CUBE_BASEM)
        cond = _le(mOut - nOut + 1, xx - yy)
        xn = (xx - (mOut - nOut + 1)) * cond + (mOut + 1 - xx) * (1 - cond)
        yn = yy * cond + (nOut + 1 - yy) * (1 - cond)
        wc = wc0 * n2
        x = xn
        y = yn
        m = mOut
        n = nOut
        asq = gq
        ask = gk
        ok = ok0
    else:
        a = r - rw - r0p - r1
        ok0, wc0, n2i, gi, xx, yy, mm, nn, pm, qm, mo0, no0, gq, gk = _ctnd_dense_core(
            constInfo, 3, r2, 1, j, a, 2, 1, cuq, cuk, usedq, usedk
        )
        # flag=2 的列偏移用原始 s2Outer/2（deter_david.h CalTNDCausalIndex
        # 的 coordinateInfo.s2Outer/NUM_TWO），不是虚拟 vn。
        mOut = _ceil_tz(gq, CUBE_BASEM)
        nOut = _ceil_tz(gk, CUBE_BASEM)
        wc = wc0 * n2
        x = xx + nOut // 2
        y = yy
        m = mOut
        n = nOut
        asq = gq
        ask = gk
        ok = ok0
    z = pl.astype(0, pl.DT_INT64)
    return ok, wc, x, y, m, n, asq, ask, z, z


def _ctnd_gqa_causal(
    constInfo, c, k, roundId, rw, r0p, r1, r2, cd, cuq, cuk, usedq, usedk
):
    N2 = constInfo.n2Size
    g = pl.max(constInfo.gSize, 1)
    kk = pl.max(k, 1)
    j = c + 1
    r = roundId + 1
    N2_1 = N2 // 2
    k2 = _ceil_tz(kk, pl.max(N2, 1))
    k1 = kk - k2
    ok = pl.astype(0, pl.DT_INT64)
    wc = pl.astype(0, pl.DT_INT64)
    n2i = pl.astype(0, pl.DT_INT64)
    gi = pl.astype(0, pl.DT_INT64)
    x = pl.astype(0, pl.DT_INT64)
    y = pl.astype(0, pl.DT_INT64)
    m = pl.astype(0, pl.DT_INT64)
    n = pl.astype(0, pl.DT_INT64)
    asq = pl.astype(0, pl.DT_INT64)
    ask = pl.astype(0, pl.DT_INT64)
    nocd = pl.min(pl.max(1 - cd, 0), 1)
    cond0 = pl.min(nocd + cd * _in_range(j, 1, k1), 1) * _le(r, r0p)
    cond1 = pl.min(
        nocd * _lt(r0p, r) * _le(r, r0p + r1)
        + cd * _in_range(j, k1 + 1, kk) * _le(r, r1),
        1,
    )
    cond2 = pl.min(
        (nocd + cd * _in_range(j, k1 + 1, kk)) * (1 - cond0) * (1 - cond1), 1
    )
    if cond0 == 1:
        ok0, wc0, n2i0, gi0, xx, yy, mm, nn, pm, qm, mo0, no0, gq, gk = (
            _ctnd_dense_core(
                constInfo, 1, r0p, N2_1, j, r, 0, g, cuq, cuk, usedq, usedk
            )
        )
        # GQA 反变换用原始 s1Outer/s2Outer（deter_david.h CalTNDGQACausalIndex），
        # flag0 里 n = Min(m, n)，均为 CalVirtualIndex 之前的原始 outer。
        mOut = _ceil_tz(gq, CUBE_BASEM)
        nOut = _ceil_tz(gk, CUBE_BASEM)
        nn2 = pl.min(mOut, nOut)
        cm = _le(mOut - nn2 + 1, xx - yy)
        xn = (xx - (mOut - nn2 + 1)) * cm + (mOut + 1 - xx) * (1 - cm)
        yn = yy * cm + (nn2 + 1 - yy) * (1 - cm)
        wc = wc0
        n2i = (2 * n2i0 - 1) * cm + (2 * n2i0) * (1 - cm)
        gi = gi0
        x = xn
        y = yn
        m = mOut
        n = nn2
        asq = gq
        ask = gk
        ok = ok0
    elif cond1 == 1:
        curR = r * cd + (r - r0p) * (1 - cd)
        curC = (j - k1) * cd + j * (1 - cd)
        ok0, wc0, n2i0, gi0, xx, yy, mm, nn, pm, qm, mo0, no0, gq, gk = (
            _ctnd_dense_core(
                constInfo, 2, r1, 1, curC, curR, 1, g, cuq, cuk, usedq, usedk
            )
        )
        mOut = _ceil_tz(gq, CUBE_BASEM)
        nOut = _ceil_tz(gk, CUBE_BASEM)
        nn2 = pl.min(mOut, nOut)
        cm = _le(mOut - nn2 + 1, xx - yy)
        xn = (xx - (mOut - nn2 + 1)) * cm + (mOut + 1 - xx) * (1 - cm)
        yn = yy * cm + (nn2 + 1 - yy) * (1 - cm)
        wc = wc0
        n2i = N2
        gi = gi0
        x = xn
        y = yn
        m = mOut
        n = nn2
        asq = gq
        ask = gk
        ok = ok0
    elif cond2 == 1:
        curR = (r - r1) * cd + (r - r0p - r1) * (1 - cd)
        curC = (j - k1) * cd + j * (1 - cd)
        ok0, wc0, n2i0, gi0, xx, yy, mm, nn, pm, qm, mo0, no0, gq, gk = (
            _ctnd_dense_core(
                constInfo, 3, r2, 1, curC, curR, 2, g, cuq, cuk, usedq, usedk
            )
        )
        mOut = _ceil_tz(gq, CUBE_BASEM)
        nOut = _ceil_tz(gk, CUBE_BASEM)
        nn2 = pl.min(mOut, nOut)
        wc = wc0
        n2i = N2
        gi = gi0
        x = xx + nn2 // 2
        y = yy
        m = mOut
        n = nn2
        asq = gq
        ask = gk
        ok = ok0
    z = pl.astype(0, pl.DT_INT64)
    return ok, wc, n2i, gi, x, y, m, n, asq, ask, z, z


def _ctnd_band_mha(constInfo, c, k, roundId, r0, r1, cuq, cuk, usedq, usedk):
    n2 = constInfo.n2Size
    kk = pl.max(k, 1)
    B = constInfo.bSize
    j = c + 1
    N11 = n2 // kk
    N12 = n2 % kk
    r = roundId + 1
    ok = pl.astype(0, pl.DT_INT64)
    wc = pl.astype(0, pl.DT_INT64)
    x = pl.astype(0, pl.DT_INT64)
    y = pl.astype(0, pl.DT_INT64)
    m = pl.astype(0, pl.DT_INT64)
    n = pl.astype(0, pl.DT_INT64)
    p = pl.astype(0, pl.DT_INT64)
    q = pl.astype(0, pl.DT_INT64)
    mo = pl.astype(0, pl.DT_INT64)
    no = pl.astype(0, pl.DT_INT64)
    asq = pl.astype(0, pl.DT_INT64)
    ask = pl.astype(0, pl.DT_INT64)
    if r <= r0:
        wb = pl.astype(0, pl.DT_INT64)
        p0 = pl.astype(0, pl.DT_INT64)
        sq, sk, am, an, pm, qm, mof, nof, whole = _ctnd_band_whole_geom(
            constInfo, 0, cuq, cuk, usedq, usedk
        )
        p1 = whole * N11
        while (wb + 1) < B and r > p1:
            wb = wb + 1
            p0 = p1
            sq, sk, am, an, pm, qm, mof, nof, whole = _ctnd_band_whole_geom(
                constInfo, wb, cuq, cuk, usedq, usedk
            )
            p1 = p0 + whole * N11
        a = r - p0
        sq, sk, am, an, pm, qm, mof, nof, whole = _ctnd_band_whole_geom(
            constInfo, wb, cuq, cuk, usedq, usedk
        )
        rb = pl.max(whole, 1)
        while a > rb * N11 and wb < B - 1:
            wb = wb + 1
            a = a - rb * N11
            sq, sk, am, an, pm, qm, mof, nof, whole = _ctnd_band_whole_geom(
                constInfo, wb, cuq, cuk, usedq, usedk
            )
            rb = pl.max(whole, 1)
        a0 = _nz(a % rb, rb)
        packed = _ctnd_pos_whole_pack(am, an, pm, qm, a0)
        _, xx, yy = _unpack_wxy(packed, pl.max(am, 1), pl.max(an, 1))
        wh = (a - 1) // rb * k + j
        wc = wb * n2 + wh
        x = xx
        y = yy
        m = am
        n = an
        p = pm
        q = qm
        mo = mof
        no = nof
        asq = sq
        ask = sk
        ok = pl.astype(1, pl.DT_INT64)
    else:
        a = r - r0
        ok0, wc0, n2i, gi, xx, yy, mm, nn, pm, qm, mof, nof, gq, gk = _ctnd_dense_core(
            constInfo, 4, r1, N12, j, a, 0, 1, cuq, cuk, usedq, usedk
        )
        b2 = _nz(wc0 % pl.max(N12, 1), pl.max(N12, 1))
        wb2 = _ceil_tz(wc0, pl.max(N12, 1)) - 1
        wc = wb2 * n2 + N11 * k + b2
        wb2 = pl.min(pl.max(wb2, 0), B - 1)
        _, _, um, un, up, uq, umo, uno, _ = _ctnd_band_whole_geom(
            constInfo, wb2, cuq, cuk, usedq, usedk
        )
        xx, yy, valid = _ctnd_unfold(um, un, up, uq, xx, yy)
        x = xx
        y = yy
        m = um
        n = un
        p = up
        q = uq
        mo = umo
        no = uno
        asq = gq
        ask = gk
        ok = ok0 * valid
    return ok, wc, x, y, m, n, p, q, mo, no, asq, ask


def _ctnd_gqa_band(constInfo, c, k, roundId, r1, cuq, cuk, usedq, usedk):
    N2 = constInfo.n2Size
    g = pl.max(constInfo.gSize, 1)
    j = c + 1
    r = roundId + 1
    ok = pl.astype(0, pl.DT_INT64)
    wc = pl.astype(0, pl.DT_INT64)
    n2i = pl.astype(0, pl.DT_INT64)
    gi = pl.astype(0, pl.DT_INT64)
    x = pl.astype(0, pl.DT_INT64)
    y = pl.astype(0, pl.DT_INT64)
    m = pl.astype(0, pl.DT_INT64)
    n = pl.astype(0, pl.DT_INT64)
    p = pl.astype(0, pl.DT_INT64)
    q = pl.astype(0, pl.DT_INT64)
    mo = pl.astype(0, pl.DT_INT64)
    no = pl.astype(0, pl.DT_INT64)
    asq = pl.astype(0, pl.DT_INT64)
    ask = pl.astype(0, pl.DT_INT64)
    if r <= r1:
        ok0, wc0, n2i0, gi0, xx, yy, mm, nn, pm, qm, mof, nof, gq, gk = (
            _ctnd_dense_core(constInfo, 4, r1, N2, j, r, 0, g, cuq, cuk, usedq, usedk)
        )
        wb2 = pl.min(pl.max(wc0 - 1, 0), constInfo.bSize - 1)
        _, _, um, un, up, uq, umo, uno, _ = _ctnd_band_whole_geom(
            constInfo, wb2, cuq, cuk, usedq, usedk
        )
        xx, yy, valid = _ctnd_unfold(um, un, up, uq, xx, yy)
        wc = wc0
        n2i = n2i0
        gi = gi0
        x = xx
        y = yy
        m = um
        n = un
        p = up
        q = uq
        mo = umo
        no = uno
        asq = gq
        ask = gk
        ok = ok0 * valid
    return ok, wc, n2i, gi, x, y, m, n, p, q, mo, no, asq, ask


def _ctnd_align64(v):
    return ((v + 63) // 64) * 64


def _ctnd_actual_valid(constInfo, b0, s1o, s2o, cuq, cuk, usedq, usedk):
    if mask_mode == 0:
        return pl.astype(1, pl.DT_INT64)
    bSafe = pl.min(pl.max(b0, 0), pl.max(constInfo.bSize - 1, 0))
    sq, sk = _tnd_len(constInfo, bSafe, cuq, cuk, usedq, usedk)
    maxD = constInfo.s1Size - constInfo.s2Size
    calcS1 = constInfo.s1Token - maxD + sq - sk
    calcS2 = constInfo.s2Token + maxD - sq + sk
    s2Left = s2o * CUBE_BASEN
    s2Right = pl.min((s2o + 1) * CUBE_BASEN, sk)
    s2SparseLeft = pl.max(CUBE_BASEM * s1o - calcS1, 0)
    s2SparseLeft = s2SparseLeft // 64 * 64
    s2SparseRight = _ctnd_align64(
        pl.min(CUBE_BASEM * (s1o + 1), constInfo.s1Size) + calcS2
    )
    s2SparseRight = pl.min(s2SparseRight, sk)
    return _lt(s2Left, s2SparseRight) * _lt(s2SparseLeft, s2Right)


def _ctnd_pack(constInfo, ok, b0, n2o, go, s1o, s2o):
    g = pl.max(constInfo.gSize, 1)
    n2 = constInfo.n2Size
    s1O = constInfo.s1Outer
    s2O = constInfo.s2Outer
    ok2 = (
        ok
        * _in_range(b0, 0, constInfo.bSize - 1)
        * _in_range(n2o, 0, n2 - 1)
        * _in_range(go, 0, g - 1)
        * _in_range(s1o, 0, s1O - 1)
        * _in_range(s2o, 0, s2O - 1)
    )
    fused = ((b0 * n2 + n2o) * g + go) * s1O * s2O + s2o * s1O + s1o
    return pl.astype(fused, pl.DT_INT64) * ok2 + pl.astype(-1, pl.DT_INT64) * (1 - ok2)


def _ctnd_gidx(
    constInfo,
    cBlockIdx,
    coreNum,
    roundId,
    cuq,
    cuk,
    usedq,
    usedk,
    causal_plan=None,
    band_plan=None,
    all_square=0,
    plan_off=-1,
    plan_max_round=-1,
    meta=None,
):
    n2 = constInfo.n2Size
    g = pl.max(constInfo.gSize, 1)
    n1 = n2 * g
    if mask_mode == 0:
        return _ctnd_dense_gidx(
            constInfo,
            cBlockIdx,
            coreNum,
            roundId,
            cuq,
            cuk,
            usedq,
            usedk,
            plan_off,
            plan_max_round,
            meta,
        )
    if mask_mode == 3 and all_square == 1:
        mp = causal_plan.mp
        rw = causal_plan.rw
        r0p = causal_plan.r0
        r1 = causal_plan.r1
        r2 = causal_plan.r2
        cd = causal_plan.cd
        mr = roundId
        parity = pl.astype(0, pl.DT_INT64)
        if roundId >= mp:
            mr = roundId - mp
            parity = pl.astype(1, pl.DT_INT64)
        if g == 1:
            ok, wc, x, y, m, n, asq, ask, mo, no = _ctnd_causal_mha(
                constInfo,
                cBlockIdx,
                coreNum,
                mr,
                rw,
                r0p,
                r1,
                r2,
                cuq,
                cuk,
                usedq,
                usedk,
            )
            b0 = _ceil_tz(wc, pl.max(n1, 1)) - 1
            n1i = wc - b0 * n1 - 1
            n2o = n1i // g
            go = n1i % g
        else:
            ok, wc, n2i, gi, x, y, m, n, asq, ask, mo, no = _ctnd_gqa_causal(
                constInfo,
                cBlockIdx,
                coreNum,
                mr,
                rw,
                r0p,
                r1,
                r2,
                cd,
                cuq,
                cuk,
                usedq,
                usedk,
            )
            b0 = wc - 1
            n2o = n2i - 1
            go = gi - 1
        s1o = x - 1 + mo
        s2o = 2 * (y - 1 + no) + parity
        ok = ok * _ctnd_actual_valid(constInfo, b0, s1o, s2o, cuq, cuk, usedq, usedk)
        return _ctnd_pack(constInfo, ok, b0, n2o, go, s1o, s2o)
    mp = band_plan.mp
    r0 = band_plan.r0
    r1 = band_plan.r1
    mr = roundId
    parity = pl.astype(0, pl.DT_INT64)
    if roundId >= mp:
        mr = roundId - mp
        parity = pl.astype(1, pl.DT_INT64)
    if g == 1:
        ok, wc, x, y, m, n, p, q, mo, no, asq, ask = _ctnd_band_mha(
            constInfo, cBlockIdx, coreNum, mr, r0, r1, cuq, cuk, usedq, usedk
        )
        b0 = _ceil_tz(wc, pl.max(n1, 1)) - 1
        n1i = wc - b0 * n1 - 1
        n2o = n1i // g
        go = n1i % g
    else:
        ok, wc, n2i, gi, x, y, m, n, p, q, mo, no, asq, ask = _ctnd_gqa_band(
            constInfo, cBlockIdx, coreNum, mr, r1, cuq, cuk, usedq, usedk
        )
        b0 = wc - 1
        n2o = n2i - 1
        go = gi - 1
    s1o = x - 1 + mo
    s2o = 2 * (y - 1 + no) + parity
    ok = ok * _ctnd_actual_valid(constInfo, b0, s1o, s2o, cuq, cuk, usedq, usedk)
    return _ctnd_pack(constInfo, ok, b0, n2o, go, s1o, s2o)


def _ctnd_dense_gidx(
    constInfo,
    cBlockIdx,
    coreNum,
    roundId,
    cuq,
    cuk,
    usedq,
    usedk,
    plan_off=-1,
    plan_max_round=-1,
    meta=None,
):
    plan_step = meta_plan_scalar(meta, plan_off, 0, 0, _PLAN_W_PREFIXSTEP)
    if plan_step < 1:
        plan_step = 1
    rounds = plan_max_round
    n2 = constInfo.n2Size
    g = pl.max(constInfo.gSize, 1)
    n1 = n2 * g
    B = constInfo.bSize
    s1O = constInfo.s1Outer
    s2O = constInfo.s2Outer
    j = cBlockIdx + 1
    r = roundId + 1
    ID = (j - 1) * rounds + r
    w = pl.astype(0, pl.DT_INT64)
    base = pl.astype(0, pl.DT_INT64)
    found = pl.astype(0, pl.DT_INT64)
    if plan_step == 1:
        # step==1：直接用 metadata 的 deterPrefix0 逐 batch 定位（同 AscendC）。
        for b in pl.range(0, B):
            lo = meta_plan_prefix(meta, plan_off, 0, _PLAN_W_DETERPREFIX0, b)
            hi = meta_plan_prefix(meta, plan_off, 0, _PLAN_W_DETERPREFIX0, b + 1)
            inside = _lt(lo * n1, ID) * _le(ID, hi * n1)
            take = inside * (1 - found)
            w = w * (1 - take) + pl.astype(b, pl.DT_INT64) * take
            base = base * (1 - take) + lo * take
            found = pl.min(found + take, 1)
        sq, sk = _tnd_len(constInfo, w, cuq, cuk, usedq, usedk)
        m = pl.max(_ceil_tz(sq, CUBE_BASEM), 0)
        n = pl.max(_ceil_tz(sk, CUBE_BASEN), 0)
    else:
        # step>1：先按切片前缀定位桶（AscendC GetPrefixByBidx），再在桶内用
        # cu 线性收敛（CalTNDDenseIndex 的 step 分支）。
        count = (B + plan_step) // plan_step
        wb = pl.astype(0, pl.DT_INT64)
        for k in pl.range(0, count):
            lo = meta_plan_prefix(meta, plan_off, 0, _PLAN_W_DETERPREFIX0, k)
            hi = meta_plan_prefix(meta, plan_off, 0, _PLAN_W_DETERPREFIX0, k + 1)
            is_last = 1 - pl.min(pl.max(count - 1 - k, 0), 1)
            in_hi = _le(ID, hi * n1) * (1 - is_last) + is_last
            valid = _lt(k * plan_step, B)
            inside = _lt(lo * n1, ID) * in_hi * valid
            take = inside * (1 - found)
            wb = wb * (1 - take) + pl.astype(k, pl.DT_INT64) * take
            base = base * (1 - take) + lo * take
            found = pl.min(found + take, 1)
        w = wb * plan_step
        sq, sk = _tnd_len(constInfo, w, cuq, cuk, usedq, usedk)
        m = pl.max(_ceil_tz(sq, CUBE_BASEM), 0)
        n = pl.max(_ceil_tz(sk, CUBE_BASEN), 0)
        dlt = ID - base * n1
        for _t in pl.range(0, plan_step):
            adv = _lt(m * n * n1, dlt) * _lt(w, B - 1)
            base = base + m * n * adv
            dlt = dlt - m * n * n1 * adv
            w = w + adv
            sq, sk = _tnd_len(constInfo, w, cuq, cuk, usedq, usedk)
            m = pl.max(_ceil_tz(sq, CUBE_BASEM), 0)
            n = pl.max(_ceil_tz(sk, CUBE_BASEN), 0)
    delta = ID - base * n1
    if g == 1:
        baseNum = pl.max(m * n, 1)
        mm = m
    else:
        baseNum = pl.max(m * n * g, 1)
        mm = m * g
    dN = (delta - 1) // baseNum + 1
    dd = (delta - 1) % baseNum + 1
    common = pl.max(_gcd(mm, pl.max(rounds, 1)), 1)
    t1 = pl.max(rounds // common, 1)
    t2 = mm // common
    x = (dd - 1) % pl.max(mm, 1) + 1
    y = (dd - 1) // pl.max(mm, 1) + 1
    tail = _nz(n % t1, t1)
    adjust = pl.min(pl.max(n - t1, 0), 1) * pl.min(pl.max(n - tail - y + 1, 0), 1)
    adj = _ceil_tz(y, t1)
    dd2 = dd + adj
    over = pl.min(pl.max(dd2 - adj * t2 * pl.max(rounds, 1), 0), 1)
    dd2 = dd2 - t2 * pl.max(rounds, 1) * over
    xa = (dd2 - 1) % pl.max(mm, 1) + 1
    ya = (dd2 - 1) // pl.max(mm, 1) + 1
    x = x * (1 - adjust) + xa * adjust
    y = y * (1 - adjust) + ya * adjust
    b0 = pl.astype(0, pl.DT_INT64)
    n2o = pl.astype(0, pl.DT_INT64)
    go = pl.astype(0, pl.DT_INT64)
    if g == 1:
        wc = w * n1 + dN
        b0 = _ceil_tz(wc, pl.max(n1, 1)) - 1
        n1i = wc - b0 * n1 - 1
        n2o = n1i // g
        go = n1i % g
    else:
        n2o = dN - 1
        go = _ceil_tz(x, pl.max(m, 1)) - 1
        x = _nz(x % pl.max(m, 1), pl.max(m, 1))
        b0 = w
    s1o = x - 1
    s2o = y - 1
    ok = (
        found
        * _in_range(b0, 0, constInfo.bSize - 1)
        * _in_range(n2o, 0, n2 - 1)
        * _in_range(go, 0, g - 1)
        * _in_range(s1o, 0, s1O - 1)
        * _in_range(s2o, 0, s2O - 1)
    )
    fused = ((b0 * n2 + n2o) * g + go) * s1O * s2O + s2o * s1O + s1o
    return pl.astype(fused, pl.DT_INT64) * ok + pl.astype(-1, pl.DT_INT64) * (1 - ok)


def deter_lin_max_round(
    constInfo,
    coreNum,
    cu_q_tensor=None,
    cu_kv_tensor=None,
    used_q_tensor=None,
    used_kv_tensor=None,
    plan_off=-1,
    plan_max_round=-1,
    meta=None,
):
    """主循环轮次上界。

    TND 与非 TND 的 `deterMaxRound` 均由 metadata 生产（AscendC NEW_DETER
    标量 / 非 TND host scalar）。上界只需「不小于真实轮次」，多出的空轮
    在主循环里只透传 token，不影响结果。
    """
    # maxRound（含 TND 与非 TND）由 metadata 提供，kernel 不再重算。
    # 非TND稀疏档的列奇偶展开把轮数乘2（物理128列由虚拟256列拆开）
    # s2Outer==1时第二个奇偶列physically不存在，全程无有效块，直接砍掉这半轮
    single_block_gqa_dense = (
        mask_mode == 4
        and constInfo.s1Outer == 1
        and constInfo.s2Outer == 1
        and constInfo.gSize > 1
    )
    if (
        layout != 1
        and mask_mode != 0
        and constInfo.s2Outer == 1
        and not single_block_gqa_dense
    ):
        return pl.max(plan_max_round // 2, pl.astype(0, pl.DT_INT64))
    return pl.max(plan_max_round, pl.astype(0, pl.DT_INT64))


def deter_lin_round_bounds(
    constInfo,
    coreNum,
    cu_q_tensor=None,
    cu_kv_tensor=None,
    used_q_tensor=None,
    used_kv_tensor=None,
    plan_off=-1,
    plan_max_round=-1,
    meta=None,
):
    """全体核共享的 [first, end) 物理轮次区间；不做逐核空洞压缩。

    空槽轮不出块，但必须留在轮次序列里：每个物理轮所有核各持一次
    FIX token，轮号一旦错位，跨轮的累加次序就不再固定。所以这里只给
    区间，不给逐核游标。
    """
    first = pl.astype(0, pl.DT_INT64)
    end = deter_lin_max_round(
        constInfo,
        coreNum,
        cu_q_tensor,
        cu_kv_tensor,
        used_q_tensor,
        used_kv_tensor,
        plan_off,
        plan_max_round,
        meta,
    )
    return first, end


def _fused_valid(constInfo, s1o, s2o):
    out = 1
    if mask_mode == 0:
        out = 1
    else:
        s2_left = s2o * CUBE_BASEN
        if mask_mode == 3:
            s2_ignored = constInfo.s1Size - CUBE_BASEM * (s1o + 1)
            s2_end = pl.min(pl.max(constInfo.s2Size - s2_ignored, 0), constInfo.s2Size)
            out = pl.min(pl.max(s2_end - s2_left, 0), 1)
        else:
            s2_right = pl.min((s2o + 1) * CUBE_BASEN, constInfo.s2Size)
            s2_sl = pl.max(CUBE_BASEM * s1o - constInfo.s1Token, 0)
            s2_sl = (s2_sl // 64) * 64
            row_end = pl.min(CUBE_BASEM * (s1o + 1), constInfo.s1Size)
            s2_sr = ((row_end + constInfo.s2Token + 63) // 64) * 64
            s2_sr = pl.min(s2_sr, constInfo.s2Size)
            a = pl.min(pl.max(s2_sr - s2_left, 0), 1)
            b = pl.min(pl.max(s2_right - s2_sl, 0), 1)
            out = a * b
    return out


def pack_fused(w, x, y, b, n2, g, s1_outer, s2_outer, moff, noff):
    n1 = pl.max(g * n2, 1)
    w_safe = pl.max(w, 1)
    batch = _ceil(w_safe, n1) - 1
    n1_idx = w_safe - batch * n1 - 1
    gg = pl.max(g, 1)
    n2_idx = n1_idx // gg
    g_idx = n1_idx % gg
    s1_idx = x - 1 + moff
    s2_idx = y - 1 + noff
    ok = (
        _in_range(w, 1, w)
        * _in_range(batch, 0, b - 1)
        * _in_range(n2_idx, 0, n2 - 1)
        * _in_range(g_idx, 0, g - 1)
        * _in_range(s1_idx, 0, s1_outer - 1)
        * _in_range(s2_idx, 0, s2_outer - 1)
    )
    fused = (
        ((batch * n2 + n2_idx) * g + g_idx) * s1_outer * s2_outer
        + s2_idx * s1_outer
        + s1_idx
    )
    return fused * ok + (-1) * (1 - ok)


def deter_lin_gidx(
    constInfo,
    cBlockIdx,
    coreNum,
    roundId,
    cu_q_tensor=None,
    cu_kv_tensor=None,
    used_q_tensor=None,
    used_kv_tensor=None,
    causal_plan=None,
    band_plan=None,
    all_square=0,
    plan_off=-1,
    plan_max_round=-1,
    meta=None,
):
    """(cBlockIdx, roundId) 0-based → fusedIdx，空槽 -1。

    对应 AscendC 的 CalDenseIndex / CalCausalIndex / CalBandIndex：
    mask 0 走 dense；mask 3 在 S1==S2 时走三角 causal，其余统一走 band；
    mask 4 走 band。稀疏档先在方格网格上取列，再按轮次奇偶展开回两个
    128 列块。无效块（空槽）返回 -1，主循环只推进轮次。

    TND 变长档交给 :func:`_ctnd_gidx`（AscendC CalTND* 逐位）。

    gSize 运行期：``if g == 1`` 运行期分支只执行 MHA 或 GQA 一路
    （g/use_band 与轮次无关，分支预测恒命中）。dense 档超出有效核宽的
    核整轮空转，直接短路解码，空轮扫描只付一次比较；判据与
    cal_dense / cal_gqa_dense 的 k 钳制同口径。
    """
    if constInfo.tndVariable == 1:
        return _ctnd_gidx(
            constInfo,
            cBlockIdx,
            coreNum,
            roundId,
            cu_q_tensor,
            cu_kv_tensor,
            used_q_tensor,
            used_kv_tensor,
            causal_plan,
            band_plan,
            all_square,
            plan_off,
            plan_max_round,
            meta,
        )
    k = coreNum
    j = cBlockIdx + 1
    b = constInfo.bSize
    n2 = constInfo.n2Size
    g = pl.max(constInfo.gSize, 1)
    s1o = constInfo.s1Outer
    s2o = constInfo.s2Outer
    map_n = _map_n(constInfo)
    bb = b * n2
    fused = pack_fused(-1, 0, 0, b, n2, g, s1o, s2o, 0, 0)
    dense_single_gqa = mask_mode == 4 and s1o == 1 and s2o == 1 and g > 1
    if mask_mode == 0 or dense_single_gqa:
        if g == 1:
            k_eff = pl.min(k, bb * s1o)
        else:
            k_eff = pl.min(pl.min(k, bb * g * s1o), bb * s2o)
        if cBlockIdx < k_eff:
            if g == 1:
                w, x, y = cal_dense(k, s1o, s2o, bb, j, roundId + 1)
                fused = pack_fused(w, x, y, b, n2, g, s1o, s2o, 0, 0)
            else:
                dense_round = select_gqa_dense_round(k, s1o, s2o, bb, g)
                wg, xg, yg = cal_gqa_dense(
                    k, s1o, s2o, bb, j, roundId + 1, g, dense_round
                )
                fused = pack_fused(wg, xg, yg, b, n2, g, s1o, s2o, 0, 0)
    else:
        if layout != 1 and constInfo.s2Outer == 1:
            # 单物理列：无需奇偶列展开
            r = roundId
            col_parity = pl.astype(0, pl.DT_INT64)
        else:
            r, col_parity = _split_round(
                roundId, pl.max(plan_max_round // 2, pl.astype(1, pl.DT_INT64))
            )
        actual_m, actual_n, p, q, moff, noff = band_pq(
            s1o, map_n, constInfo.s1Token, constInfo.s2Token
        )
        if mask_mode == 3:
            use_band = _use_band(constInfo)
            if use_band == 1:
                if g == 1:
                    packed = cal_band(k, actual_m, actual_n, p, q, bb, j, r + 1)
                    w, x, y = _unpack_wxy(packed, actual_m, actual_n)
                    ycol = 2 * (y + noff - 1) + col_parity + 1
                    fused = pack_fused(w, x + moff, ycol, b, n2, g, s1o, s2o, 0, 0)
                else:
                    packed_g = cal_gqa_band(
                        k, actual_m, actual_n, p, q, bb, g, j, r + 1
                    )
                    wg, xg, yg = _unpack_wxy(packed_g, actual_m, actual_n)
                    ycol = 2 * (yg + noff - 1) + col_parity + 1
                    fused = pack_fused(wg, xg + moff, ycol, b, n2, g, s1o, s2o, 0, 0)
            else:
                if g == 1:
                    packed = cal_causal(k, s1o, map_n, bb, j, r + 1)
                    w, x, y = _unpack_wxy(packed, s1o, map_n)
                    ycol = 2 * (y - 1) + col_parity + 1
                    fused = pack_fused(w, x, ycol, b, n2, g, s1o, s2o, 0, 0)
                else:
                    packed_g = cal_gqa_causal(k, s1o, map_n, bb, j, r + 1, g)
                    wg, xg, yg = _unpack_wxy(packed_g, s1o, map_n)
                    ycol = 2 * (yg - 1) + col_parity + 1
                    fused = pack_fused(wg, xg, ycol, b, n2, g, s1o, s2o, 0, 0)
        else:
            if g == 1:
                packed = cal_band(k, actual_m, actual_n, p, q, bb, j, r + 1)
                w, x, y = _unpack_wxy(packed, actual_m, actual_n)
                ycol = 2 * (y + noff - 1) + col_parity + 1
                fused = pack_fused(w, x + moff, ycol, b, n2, g, s1o, s2o, 0, 0)
            else:
                packed_g = cal_gqa_band(k, actual_m, actual_n, p, q, bb, g, j, r + 1)
                wg, xg, yg = _unpack_wxy(packed_g, actual_m, actual_n)
                ycol = 2 * (yg + noff - 1) + col_parity + 1
                fused = pack_fused(wg, xg + moff, ycol, b, n2, g, s1o, s2o, 0, 0)
    s1s = pl.max(s1o, 1)
    s2s = pl.max(s2o, 1)
    s1_idx = fused % s1s
    s2_idx = (fused % (s1s * s2s)) // s1s
    hit = pl.min(pl.max(fused + 1, 0), 1) * _fused_valid(constInfo, s1_idx, s2_idx)
    return pl.astype(fused, pl.DT_INT64) * hit + pl.astype(-1, pl.DT_INT64) * (1 - hit)


def balanced_band_state(constInfo, cBlockIdx, coreNum, plan_off, meta, b_r0):
    """Balanced no-token TND MHA band schedule state.

    All heads of a batch share the same band block geometry.  Phase 0 (first
    N11*k heads) already gives each core whole heads.  The remaining N12 heads
    are split across 2*N12 cores at a batch boundary chosen near half of the
    block-area weight, so different cores never write the same (batch, head)
    region and the global FIX token is unnecessary.
    """
    ok = pl.astype(0, pl.DT_INT64)
    r0 = b_r0
    startBatch = pl.astype(0, pl.DT_INT64)
    partCum = pl.astype(0, pl.DT_INT64)
    headIdx = pl.astype(0, pl.DT_INT64)
    if mask_mode == 4:
        B = constInfo.bSize
        k = pl.max(coreNum, 1)
        n1 = constInfo.n2Size * pl.max(constInfo.gSize, 1)
        N11 = n1 // k
        N12 = n1 - N11 * k
        dg = constInfo.gSize - 1
        one_g = pl.min(pl.max(1 - dg, 0), 1) * pl.min(pl.max(dg + 1, 0), 1)
        bOk = pl.min(pl.max(128 - B, 0), 1) * pl.min(pl.max(B - 1, 0), 1)
        tndOk = pl.min(pl.max(constInfo.tndVariable, 0), 1)
        dN = 2 * N12 - k
        pairOk = pl.min(pl.max(1 - dN, 0), 1) * pl.min(pl.max(dN + 1, 0), 1)
        nOk = pl.min(pl.max(N11, 0), 1) * pl.min(pl.max(N12, 0), 1) * pairOk
        pOk = pl.min(pl.max(plan_off + 1, 0), 1) * pl.min(pl.max(b_r0, 0), 1)
        cond = one_g * bOk * tndOk * nOk * pOk
        totalP = pl.astype(0, pl.DT_INT64)
        bestCum = pl.astype(0, pl.DT_INT64)
        bestI = pl.astype(0, pl.DT_INT64)
        bestDiff = pl.astype(0, pl.DT_INT64)
        if cond == 1:
            totalP = meta_plan_prefix(meta, plan_off, 0, PLAN_W_DETERPREFIX0, B)
            bestCum = meta_plan_prefix(meta, plan_off, 0, PLAN_W_DETERPREFIX0, 1)
            d0 = 2 * bestCum - totalP
            bestDiff = pl.max(d0, 0) - pl.min(d0, 0)
            bestI = pl.astype(1, pl.DT_INT64)
            for i in pl.range(2, B):
                cum = meta_plan_prefix(meta, plan_off, 0, PLAN_W_DETERPREFIX0, i)
                d = 2 * cum - totalP
                ad = pl.max(d, 0) - pl.min(d, 0)
                take = pl.min(pl.max(bestDiff - ad, 0), 1)
                bestDiff = bestDiff * (1 - take) + ad * take
                bestCum = bestCum * (1 - take) + cum * take
                bestI = bestI * (1 - take) + pl.astype(i, pl.DT_INT64) * take
        splitOk = pl.min(pl.max(bestCum, 0), 1) * pl.min(pl.max(totalP - bestCum, 0), 1)
        ok = cond * splitOk
        N11s = pl.max(N11, 1)
        totalArea = totalP // N11s
        splitArea = bestCum // N11s
        pair = cBlockIdx // 2
        partIdx = cBlockIdx - pair * 2
        startBatch = bestI * partIdx
        partCum = splitArea * (1 - partIdx) + (totalArea - splitArea) * partIdx
        headIdx = N11 * k + pair
    return ok, r0, startBatch, partCum, headIdx


def ctnd_band_part_coord(constInfo, startBatch, rLocal, cuq, cuk, usedq, usedk):
    """One effective band block coordinate within a batch-part, 1-based rLocal."""
    B = constInfo.bSize
    wb = pl.min(pl.max(startBatch, 0), pl.max(B - 1, 0))
    sq, sk, am, an, pm, qm, mof, nof, whole = _ctnd_band_whole_geom(
        constInfo, wb, cuq, cuk, usedq, usedk
    )
    p0 = pl.astype(0, pl.DT_INT64)
    p1 = whole
    while (wb + 1) < B and rLocal > p1:
        wb = wb + 1
        p0 = p1
        sq, sk, am, an, pm, qm, mof, nof, whole = _ctnd_band_whole_geom(
            constInfo, wb, cuq, cuk, usedq, usedk
        )
        p1 = p0 + whole
    a0 = rLocal - p0
    a0 = pl.min(pl.max(a0, 1), pl.max(whole, 1))
    packed = _ctnd_pos_whole_pack(am, an, pm, qm, a0)
    _, xx, yy = _unpack_wxy(packed, pl.max(am, 1), pl.max(an, 1))
    return wb, xx, yy, am, an, pm, qm, mof, nof, sq, sk


def balanced_band_gidx(
    constInfo,
    cBlockIdx,
    coreNum,
    t,
    balR0,
    balStartBatch,
    balPartCum,
    balHead,
    cuq,
    cuk,
    usedq,
    usedk,
    causal_plan,
    band_plan,
    all_square,
    plan_off,
    plan_max_round,
    meta,
):
    index = pl.astype(-1, pl.DT_INT64)
    if mask_mode == 4:
        phase0End = 2 * balR0
        if t < phase0End:
            parity = pl.min(pl.max(t - balR0 + 1, 0), 1)
            mr = t - parity * balR0
            virt = parity * band_plan.mp + mr
            index = deter_lin_gidx(
                constInfo,
                cBlockIdx,
                coreNum,
                virt,
                cuq,
                cuk,
                usedq,
                usedk,
                causal_plan,
                band_plan,
                all_square,
                plan_off,
                plan_max_round,
                meta,
            )
        else:
            t2 = t - phase0End
            parity = pl.min(pl.max(t2 - balPartCum + 1, 0), 1)
            rLoc = t2 - parity * balPartCum + 1
            wb, xx, yy, am, an, pm, qm, mof, nof, sq, sk = ctnd_band_part_coord(
                constInfo, balStartBatch, rLoc, cuq, cuk, usedq, usedk
            )
            s1o = xx - 1 + mof
            s2o = 2 * (yy - 1 + nof) + parity
            ok = _ctnd_actual_valid(constInfo, wb, s1o, s2o, cuq, cuk, usedq, usedk)
            index = _ctnd_pack(constInfo, ok, wb, balHead, 0, s1o, s2o)
    return index
