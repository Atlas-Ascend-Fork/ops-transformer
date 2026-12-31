# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Old arch92 main-memory slots, with a 4KiB PyPTO UB prefix.

Main UB: three interleaved MM1/MM2 pairs, then three dS/stats/P groups.
SFMG is computed in the pre phase; pre/main/post share UB across barriers.
"""

from fag_common import (
    CUBE_BASEM,
    CUBE_BASEN,
    D_CHUNK_MAXW,
    D_NCHUNKS,
    D_PHYS_W,
    HEAD_DIM_ALIGN,
    NZP_ROWS,
    VECTOR_BASEM,
    VECTOR_BASEN,
)

# 768 是「按窗重装」档：D_PHYS_W[768] 仍是 256，所以下面每一张图的几何与 256 档
# 完全相同，L1 刚好铺满 512KB；差别只在 cube 侧每个 256 列窗都要从 GM 重装一次。
_TIERS = (64, 128, 192, 256, 768)
_L1_BYTES = 512 * 1024
_L0AB_BYTES = 64 * 1024
_L0C_BYTES = 256 * 1024
_UB_BYTES = 384 * 1024
_CV_SLOTS = {"mm1_res": 3, "mm2_res": 3, "ds": 1, "p": 1, "ds_t": 1, "p_t": 1}


def _build_cv_mutex():
    table, nxt = ({}, 0)
    for name, n in _CV_SLOTS.items():
        table[name] = list(range(nxt, nxt + n))
        nxt += n
    return (table, nxt)


_CV_MTX, _CV_RESERVED = _build_cv_mutex()


class _MutexPool:
    """一侧核的 buffer-id 顺序发号器。

    一律顺序发号、绝不复用：id 只要单射就正确，而「同一地址挂了不同号」才是
    真正的 bug（互斥直接消失，且不会当场报错）。别名视图不在这里申请号，它们
    直接引用被别名那块 buffer 的记录，同号是结构保证而非人为约定。
    """

    LIMIT = 32

    def __init__(self, side, tag):
        self._side, self._tag = (side, tag)
        self._next = _CV_RESERVED
        self.owners = {i: f"{n}(CV)" for n, ids in _CV_MTX.items() for i in ids}

    def take(self, label, count):
        if self._next + count > self.LIMIT:
            raise AssertionError(
                f"{self._side}({self._tag}) mutex overflow: need {self._next + count} ids, LIMIT={self.LIMIT}"
            )
        ids = list(range(self._next, self._next + count))
        self._next += count
        for i in ids:
            self.owners[i] = label
        return ids

    def report(self):
        free = sorted(set(range(self.LIMIT)) - set(self.owners))
        lines = [
            f"{self._side}({self._tag}): 用了 {len(self.owners)}/{self.LIMIT}，空闲 {len(free)} 个 -> {free}"
        ]
        for i in sorted(self.owners):
            lines.append(f"   {i:>2}  {self.owners[i]}")
        return "\n".join(lines)


class _Arena:
    """一块片上内存的顺序铺排。

    只在 import 期执行，绝不进 trace：导出的永远是 int / list[int] 的平表，
    因为 tile 的 ``addrs=`` / ``mutex_ids=`` 只接受 trace 期常量。

    ``capacity`` 是**绝对上限**（含 ``base`` 之前的保留区），越界即断言失败。
    """

    def __init__(self, name, capacity, pool, base=0):
        self._name = name
        self._cap = capacity
        self._pool = pool
        self._cur = base
        self.map = []

    def buf(self, label, nbytes, slots=1, align=1, cv=None, ids=None):
        if ids is None:
            ids = list(_CV_MTX[cv]) if cv else self._pool.take(label, slots)
        return {"addrs": self._place(label, nbytes, len(ids), align, ids), "mutex": ids}

    def _place(self, label, nbytes, count, align, ids):
        addrs = []
        for i in range(count):
            self._cur = self._cur + align - 1 & ~(align - 1)
            addrs.append(self._cur)
            self.map.append(
                (f"{label}[{i}]" if count > 1 else label, self._cur, nbytes, ids[i])
            )
            self._cur += nbytes
        if self._cur > self._cap:
            raise AssertionError(
                f"{self._name}: used 0x{self._cur:X} > cap 0x{self._cap:X}"
            )
        return addrs

    def describe(self):
        def size(n):
            return f"{n // 1024}KB" if n >= 1024 else f"{n}B"

        lines = [
            f"{self._name}: 用到 0x{self._cur:06X}（{size(self._cur)} / {size(self._cap)}，余 {size(self._cap - self._cur)}）"
        ]
        for label, addr, nbytes, mid in self.map:
            lock = f"mutex {mid}" if mid is not None else ""
            lines.append(f"  0x{addr:06X}  {size(nbytes):>5}  {label:<12}{lock}")
        return "\n".join(lines)


def _addrs(table, field):
    return {w: table[w][field]["addrs"] for w in table}


def _addr(table, field):
    return {w: table[w][field]["addrs"][0] for w in table}


def _mutex(table, field):
    return {w: table[w][field]["mutex"] for w in table}


def _flat(table, field):
    return list(table[HEAD_DIM_ALIGN][field]["mutex"])


def _build_l1(width, pool):
    """Old arch92 allocation order: dS/P, Q/dO pool, K/V pool."""
    physical_width = D_PHYS_W[width]
    ar = _Arena(f"L1 d_align={width}", _L1_BYTES, pool)
    ds = ar.buf("ds", 256 * 128 * 2, cv="ds")
    p = ar.buf("p", 256 * 128 * 2, cv="p")
    do = ar.buf("do", 256 * physical_width * 2, slots=2 if width <= 128 else 1)
    q = ar.buf("q", 256 * physical_width * 2, slots=2 if width <= 128 else 1)
    if width <= 192:
        k = ar.buf("k", 128 * physical_width * 2, slots=2)
        # Old kBuffIdx starts at 0 and toggles before the first MM12 load.
        k = {key: list(reversed(value)) for key, value in k.items()}
        v = ar.buf("v", 128 * physical_width * 2)
    else:
        v = ar.buf("v", 128 * physical_width * 2)
        k = ar.buf("k", 128 * physical_width * 2)
    # NZ [S2,D] and ZN [D,S2] are byte-identical transpose views.
    return {
        "q": q,
        "do": do,
        "k": k,
        "k_nd": k,
        "v": v,
        "ds": ds,
        "p": p,
        "_arenas": [ar],
    }


ACC_COLS = {w: max(CUBE_BASEN, D_CHUNK_MAXW[w]) for w in _TIERS}


def _build_l0ab(width, pool):
    """128x128 microtiles, two 32KiB slots in each 64KiB operand memory."""
    a = _Arena(f"L0A d_align={width}", _L0AB_BYTES, pool)
    b = _Arena(f"L0B d_align={width}", _L0AB_BYTES, pool)
    return {
        "l0a": a.buf("l0a", 128 * 128 * 2, slots=2),
        "l0b": b.buf("l0b", 128 * 128 * 2, slots=2),
        "_arenas": [a, b],
    }


def _build_l0ab_d192dv128(pool, ids):
    """D192/Dv128 档 L0A 窄/宽双环（同池共址 64KB）。

    MM12 的 A 侧实际只用 [64,128]=16KB 微块；原 2x32KB 环上每 stripe
    3 次 next() 必然折返，A 搬运等 MMAD 释放槽位时堵塞 in-order 的
    mte2 队列（后面的 B 搬运跟着排队，MAC 饿死，mac 0.65 的主因）。
    改为 4x[64,128] 窄槽（MM12 专用，next() 复用距离翻倍到 4 次搬运，
    覆盖 MMAD ~0.55us 往返）；MM3/4/5 的 [128,128] 宽 A 块改走跨两窄
    槽的对视图（+0/+32KB，物理连续），mutex 持窄槽 id 对与 MM12 交叉
    互斥。L0B 不变（B 侧块无法收窄，64KB 硬墙）。

    mutex id 跨 key 复用：窄槽 4 id 显式取标准 l0a 的 2 个（dv128 key
    内该组被剪枝、id 空闲且同属 L0A 地址域）+ DVRES[192] acc_ring 的
    2 个（(192,192) 专属图，与 (192,128) 不同 tiling key 永不共存）；
    单 kernel 内 id 单射即正确，跨 key 重叠与地址重叠同理无害。
    """
    a = _Arena("L0A-NS d192dv128", _L0AB_BYTES, pool)
    n = a.buf("l0a_n", 64 * 128 * 2, slots=4, ids=ids)
    return {"l0a_n": n, "_arenas": [a]}


def _build_l0c(width, pool):
    """Four 64KiB slots; D<=128 reserves slots 2/3 for resident dK/dV."""
    ar = _Arena(f"L0C d_align={width}", _L0C_BYTES, pool)
    all_acc = ar.buf("acc", 128 * 128 * 4, slots=4)
    count = 2 if width <= 128 else 4
    acc = {key: value[:count] for key, value in all_acc.items()}
    dk = {key: value[2:3] for key, value in all_acc.items()}
    dv = {key: value[3:4] for key, value in all_acc.items()}
    return {"acc": acc, "dk": dk, "dv": dv, "_arenas": [ar]}


def _build_l1_d192dv128(pool, plain):
    """D192/Dv128 档独立 L1 图：dO/V 按 dv=128 定宽，Q 双槽免 MM4 重装。

    ds 64K + p 64K + do 64K(dv 宽,单槽) + q 2×96K(双槽) + k 2×48K
    + v 32K(dv 宽) = 512K 精确铺满。Q 双槽走 JIT 转环（MM12(cur) 写
    current 槽、MM4(prev) 读 previous 槽，互不覆写），MM4 免去每 task
    96K 的 GM->L1 整段重装；dO 仍单槽（MM5 保持整段重装，槽在
    MM12(cur) 消费后空闲）。K/V 必须建在本图内——若复用 _L1[192] 的
    K 槽(320K..416K)会与 Q 双槽地址重叠。与 _build_l1(192) 不同
    tiling key，互斥使用。

    mutex 复用：本图与普通 192 档的 L1/L0C 图不同 tiling key，一个
    trace 里只会激活其一（mutex 号按编译产物记账，号只需在单个 trace
    内单射）。同名 buffer 直接沿用 plain 的号；q 第二槽用池新号（192
    池 29/32，尚有空闲），不与任何图共享。
    """
    ar = _Arena("L1 d192 dv128", _L1_BYTES, pool)
    ds = ar.buf("ds", 256 * 128 * 2, cv="ds")
    p = ar.buf("p", 256 * 128 * 2, cv="p")
    do = ar.buf("do", 256 * 128 * 2, slots=1, ids=plain["do"]["mutex"])
    qIds = plain["q"]["mutex"] + pool.take("q_dvne_prev", 1)
    q = ar.buf("q", 256 * 192 * 2, slots=2, ids=qIds)
    k = ar.buf("k", 128 * 192 * 2, slots=2, ids=plain["k"]["mutex"])
    # Old kBuffIdx starts at 0 and toggles before the first MM12 load.
    k = {key: list(reversed(value)) for key, value in k.items()}
    v = ar.buf("v", 128 * 128 * 2, slots=1, ids=plain["v"]["mutex"])
    return {
        "q": q,
        "do": do,
        "k": k,
        "k_nd": k,
        "v": v,
        "ds": ds,
        "p": p,
        "_arenas": [ar],
    }


def _build_l0c_d192dv128(pool):
    """D192/Dv128 常驻档：acc 96K + dK 96K 常驻 + dV 64K 常驻 = 256K。

    对齐 david 的 isDkvL0CResidentForD192Dv128 与 arch35 的 gs_dv128 表：
    dK/dV 跨任务驻留（init/flush 由 dkvAcc/flushDkv 决定，不再每任务
    L0C<->GM 往返）；dQ 用 acc 整段单槽，MM12 的 qk/dxv 别名在 acc 段头部
    （+0/+32K），由共享 mutex 串行。acc/dK 各为 96K 一段，配 N128(+0)/
    N64(+64K) 两个紧凑视图；与 _build_l0c(192) 的 4 槽共享池互斥
    （不同 tiling key），地址重叠无害。
    """
    ar = _Arena("L0C d192 dv128", _L0C_BYTES, pool)
    acc_ids = pool.take("acc_dv128", 3)
    acc = ar.buf("acc_dv128", 128 * 192 * 4, ids=acc_ids[:1])
    dk = ar.buf("dk192", 128 * 192 * 4)
    dv = ar.buf("dv128", 128 * 128 * 4)
    return {"acc": acc, "acc_split": acc_ids, "dk": dk, "dv": dv, "_arenas": [ar]}


def _build_l0c_dv_resident(pool, width):
    """(192,192)/(256,256) 仅 dV 常驻档：共享环 2×64K + dV 96K/128K。

    对齐 david isDvL0CResidentForD192ToD256（l0cSharedBufNum=2）与 arch35 的
    iterate_mm_pdy_gs_dv256 / _resident_n_pair：dV 跨任务在专属段续积（init 由
    dkvAcc==0 决定、flush 由 flushDkv 决定），dK/dQ/MM12 的瞬态 FIX 全部走
    2×64K 共享环。dV 段配 N128(+0)/Ntail(+64K) 两个紧凑视图，尾宽运行期按
    dvSize 钳制（arch35 口径）。与 _build_l0c(width) 的 4 槽环不同 tiling key，
    地址重叠无害。
    """
    ar = _Arena(f"L0C d{width} dv-resident", _L0C_BYTES, pool)
    acc = ar.buf("acc_ring", 128 * 128 * 4, slots=2)
    dv = ar.buf("dv_res", 128 * width * 4)
    return {"acc": acc, "dv": dv, "_arenas": [ar]}


UB_HEAD_RESERVE = 4096
_UB_ROW_SLOT = 512
PRE_ELEMS = {64: 63488, 128: 63488, 192: 63360, 256: 63360, 768: 63360}
POST_ELEMS = {w: 128 * 224 for w in _TIERS}
# 零环与 16-bit 拷贝 staging 分区：4 个 48KB 零槽挂在 2 个 mutex id 上
# (2 深 DMA 流水；槽 0/2 与 1/3 共享 id 只是过度串行化，安全)。拷贝区独立
# 48KB 独立 mutex，让零 store 与 pad 拷贝 load 可在不同核 DMA 队列上并发。
UB_HEAD_RESERVE = 4096
_UB_ROW_SLOT = 512
# Streaming pre-zero chunk, sized per d_align so it stays disjoint from the
# full-Dv front buffers. D<=128 and D=192/256 use large tiles (fewer stores);
# the 768 tier only has room for 8KiB because front already needs ~364KiB.
PRE_CHUNK_BYTES = {
    64: 256 * 1024,
    128: 256 * 1024,
    192: 192 * 1024,
    256: 192 * 1024,
    # 768: 64K (was upstream's 8K). D>256 workspaces are the largest, so the
    # streaming zero's per-store overhead dominated there; 64K cuts the store
    # count 8x. Front rows drop 60 -> 48 to pay for it (still one full-Dv pass
    # per row): 4*48*768*2 + 2*48*8*4 = 297984B, front ends 0x59C00 < sink 0x5E000.
    768: 64 * 1024,
}
PRE_CHUNK_ELEMS = {w: b // 4 for w, b in PRE_CHUNK_BYTES.items()}
POST_ELEMS = {w: 128 * 224 for w in _TIERS}
# Old host DoPreSfmgTiling: four FP16 inputs and two 8-float outputs per row.
# The front phase owns the UB tail after the fixed streaming pre-zero tile,
# so y/dy are full-Dv tiles with a 128-column-padded row stride.
# 192 -> 256 matches AscendC's D192/Dv128 TEMP_DIM_ALIGN_256 path and keeps
# the 64-column tail chunk inside its own row for the 128-lane VF load.
PRE_STRIDE = {64: 128, 128: 128, 192: 256, 256: 256, 768: 768}
# Rows per front loop. 768 keeps the four input buffers + two outputs under
# the 384KiB UB cap with a 64K streaming pre-zero tile:
# 4*48*768*2 + 2*48*8*4 = 297984B from base 0x11000, ending at 0x59C00.
FRONT_ROWS = {64: 64, 128: 64, 192: 64, 256: 64, 768: 48}
# DN-layout fp32 tiles require Rows * sizeof(float) to be 32B aligned.
FRONT_SFMG_ROWS = {w: (r + 7) // 8 * 8 for w, r in FRONT_ROWS.items()}


def _build_ub(width, pool):
    shared = _Arena("UB mm1/mm2", _UB_BYTES, pool, base=UB_HEAD_RESERVE)
    mm1 = {"addrs": [], "mutex": list(_CV_MTX["mm1_res"])}
    mm2 = {"addrs": [], "mutex": list(_CV_MTX["mm2_res"])}
    for slot in range(3):
        for name, record in (("mm1", mm1), ("mm2", mm2)):
            record["addrs"].extend(
                shared._place(name, 32768, 1, 1, [record["mutex"][slot]])
            )
    main = _Arena("UB main", _UB_BYTES, pool, base=shared._cur)
    ds = {"addrs": [], "mutex": pool.take("ds_out", 3)}
    stats = {"addrs": [], "mutex": pool.take("max_sum_sfmg", 3)}
    p = {"addrs": [], "mutex": pool.take("p_out", 3)}
    for slot in range(3):
        for name, rec, size in (
            ("ds_out", ds, 16640),
            ("max_sum_sfmg", stats, 4352),
            ("p_out", p, 16640),
        ):
            rec["addrs"].extend(main._place(name, size, 1, 1, [rec["mutex"][slot]]))
    lse = {"addrs": [a + 2048 for a in stats["addrs"]], "mutex": stats["mutex"]}
    sfmg = {"addrs": [a + 4096 for a in stats["addrs"]], "mutex": stats["mutex"]}
    pre = _Arena(f"UB pre d_align={width}", _UB_BYTES, pool, base=UB_HEAD_RESERVE)
    zero = pre.buf("pre_zero", PRE_CHUNK_BYTES[width])
    # Pre-zero occupies [0x1000, 0x3000); front starts after it and uses the
    # full four-input/two-output budget:
    #   y[2], dy[2] of FRONT_ROWS x PRE_STRIDE, plus two sfmg outputs.
    # 768 uses 60 rows so the front end stays below the fixed sink base 0x5E000.
    front = _Arena(
        "UB pre SFMG", _UB_BYTES, pool, base=UB_HEAD_RESERVE + PRE_CHUNK_BYTES[width]
    )
    y = front.buf("y", FRONT_ROWS[width] * PRE_STRIDE[width] * 2, slots=2)
    dy = front.buf("dy", FRONT_ROWS[width] * PRE_STRIDE[width] * 2, slots=2)
    front_sfmg = front.buf("front_sfmg", FRONT_ROWS[width] * 8 * 4, slots=2)
    post = _Arena(f"UB post d_align={width}", _UB_BYTES, pool, base=UB_HEAD_RESERVE)
    n = POST_ELEMS[width]
    f32 = {"addrs": [], "mutex": pool.take("post_f32", 2)}
    f16 = {"addrs": [], "mutex": pool.take("post_f16", 2)}
    for slot in range(2):
        f32["addrs"].extend(post._place("post_f32", n * 4, 1, 1, [f32["mutex"][slot]]))
        f16["addrs"].extend(post._place("post_f16", n * 2, 1, 1, [f16["mutex"][slot]]))
    # BN2主循环内逐task post的常驻tile[64, 128]：放main环之后
    # 固定sink基址0x5E000之前 与老post分时复用 mutex复用安全
    pipe = _Arena(f"UB pipe-post d_align={width}", _UB_BYTES, pool, base=main._cur)
    pipe_f32 = {
        "addrs": pipe._place("pipe_post_f32", 64 * 128 * 4, 1, 1, [f32["mutex"][0]]),
        "mutex": [f32["mutex"][0]],
    }
    pipe_f16 = {
        "addrs": pipe._place("pipe_post_f16", 64 * 128 * 2, 1, 1, [f16["mutex"][0]]),
        "mutex": [f16["mutex"][0]],
    }
    # dsink partial staging: own 3 slots above the maximum front extent
    # (front ends at 0x5DF00 for 768/60 rows), no P-ring alias. Mutex ids
    # reuse post-f32 round-robin: only 2 free vector ids remain in budget,
    # and different addresses sharing an id is over-serialization, safe.
    sink = _Arena("UB sink_part", _UB_BYTES, pool, base=0x05E000)
    sink_part = {
        "addrs": [],
        "mutex": [f32["mutex"][0], f32["mutex"][1], f16["mutex"][0]],
    }
    for slot in range(3):
        sink_part["addrs"].extend(
            sink._place("sink_part", 512, 1, 1, [sink_part["mutex"][slot]])
        )
    # dsink per-AIV private fp32 accumulator row [1, 512] (n1Size<=512):
    # deterministic in-order accumulation, flushed once at loop end.
    # Mutex id reuses post-f16 slot 1 (same over-serialization-safety note).
    sink_acc = {
        "addrs": sink._place("sink_acc", 2048, 1, 4, [f16["mutex"][1]]),
        "mutex": [f16["mutex"][1]],
    }
    # dropout keep-mask scratch (main vector phase only): 1KB bits + 2KB
    # counter indices + 2KB high words. 迁至 0x5C900（旧址与 dv128 dq_stage 重叠；
    # dq_stage 实际 [0x4C900,0x5C900)，新址在其尾后、sink 基址 0x5E000 前空档）。
    drop = _Arena("UB drop", _UB_BYTES, pool, base=0x05C900)
    drop_bits = {
        "addrs": drop._place("drop_bits", 1024, 1, 1, [f32["mutex"][0]]),
        "mutex": [f32["mutex"][0]],
    }
    drop_idx = {
        "addrs": drop._place("drop_idx", 2048, 1, 1, [f32["mutex"][0]]),
        "mutex": [f32["mutex"][0]],
    }
    drop_high = {
        "addrs": drop._place("drop_high", 2048, 1, 1, [f32["mutex"][0]]),
        "mutex": [f32["mutex"][0]],
    }
    assert main._cur - UB_HEAD_RESERVE == 309504
    return {
        "y": y,
        "dy": dy,
        "ds_out": ds,
        "p_out": p,
        "stats": stats,
        "sfmg": sfmg,
        "lse": lse,
        "front_sfmg": front_sfmg,
        "mm1": mm1,
        "mm2": mm2,
        "zero": zero,
        "f32": f32,
        "f16": f16,
        "pipe_f32": pipe_f32,
        "pipe_f16": pipe_f16,
        "sink_part": sink_part,
        "sink_acc": sink_acc,
        "drop_bits": drop_bits,
        "drop_idx": drop_idx,
        "drop_high": drop_high,
        "_arenas": [main, shared, pre, front, post, pipe, sink, drop],
    }


_CUBE_POOL = {w: _MutexPool("cube", f"d_align={w}") for w in _TIERS}
_VEC_POOL = {w: _MutexPool("vector", f"d_align={w}") for w in _TIERS}
_L1 = {w: _build_l1(w, _CUBE_POOL[w]) for w in _TIERS}
_L0AB = {w: _build_l0ab(w, _CUBE_POOL[w]) for w in _TIERS}
_L0C = {w: _build_l0c(w, _CUBE_POOL[w]) for w in _TIERS}
# D192/Dv128 常驻档的独立 L0C 图（与普通 192 档不同 tiling key，互斥使用）
_L0C_D192DV128 = _build_l0c_d192dv128(_CUBE_POOL[192])
L0C_ACC_D192DV128_ADDRS = _L0C_D192DV128["acc"]["addrs"]
L0C_ACC_D192DV128_MUTEX = _L0C_D192DV128["acc"]["mutex"]
# Phase 2: acc 段子槽拆链——qk@+0 / dxv@+32K / n64@+64K 各持独立 mutex，
# MM3 的 at0 视图横跨 qk+dxv 两区故持双 id。解除 MM2(qk)/MM1(dxv) 两股流
# 在 acc 段上的假串行：fix(qk) 与 MMAD(dxv) 可引擎级重叠（各自真依赖链
# ——同槽覆写 hazard——不变；MM3 的 at0/at1 双 id 保证与两链的时序）。
_ACC_D192DV128_SPLIT = _L0C_D192DV128["acc_split"]
L0C_ACC_D192DV128_QK_MTX = [_ACC_D192DV128_SPLIT[0]]
L0C_ACC_D192DV128_DXV_MTX = [_ACC_D192DV128_SPLIT[1]]
L0C_ACC_D192DV128_N64_MTX = [_ACC_D192DV128_SPLIT[2]]
L0C_ACC_D192DV128_AT0_MTX = [(_ACC_D192DV128_SPLIT[0], _ACC_D192DV128_SPLIT[1])]
L0C_ACC_D192DV128_N64_ADDR = L0C_ACC_D192DV128_ADDRS[0] + 128 * 128 * 4
L0C_DK_D192DV128_ADDRS = _L0C_D192DV128["dk"]["addrs"]
L0C_DK_D192DV128_MUTEX = _L0C_D192DV128["dk"]["mutex"]
L0C_DK_D192DV128_N64_ADDR = L0C_DK_D192DV128_ADDRS[0] + 128 * 128 * 4
L0C_DV_D192DV128_ADDRS = _L0C_D192DV128["dv"]["addrs"]
L0C_DV_D192DV128_MUTEX = _L0C_D192DV128["dv"]["mutex"]
# (192,192)/(256,256) 仅 dV 常驻档的独立 L0C 图（不同 tiling key，互斥使用）。
# dv 的尾块视图基址 = 专属段 +64K（N128 视图占 0..64K），两个档位偏移一致。
_L0C_DVRES = {w: _build_l0c_dv_resident(_CUBE_POOL[w], w) for w in (192, 256)}
# D192/Dv128 档 L0A 窄/宽双环（与普通 192 档不同 tiling key，互斥使用，
# 地址重叠无害）。宽对视图 = 窄槽 0+1 / 2+3 的 [128,128] 视图，mutex 持
# 对应窄槽 id 对（与 MM12 的窄槽锁交叉互斥）。窄槽 id 跨 key 复用标准
# l0a（dv128 key 内被剪枝）与 DVRES[192] acc_ring（(192,192) 专属图）。
_L0A_NS_D192DV128 = _build_l0ab_d192dv128(
    _CUBE_POOL[192],
    ids=list(_L0AB[192]["l0a"]["mutex"]) + list(_L0C_DVRES[192]["acc"]["mutex"]),
)
L0A_NARROW_ADDRS_D192DV128 = _L0A_NS_D192DV128["l0a_n"]["addrs"]
L0A_NARROW_MUTEX_D192DV128 = _L0A_NS_D192DV128["l0a_n"]["mutex"]
L0A_WIDE_ADDRS_D192DV128 = [
    L0A_NARROW_ADDRS_D192DV128[0],
    L0A_NARROW_ADDRS_D192DV128[2],
]
L0A_WIDE_MUTEX_D192DV128 = [
    (L0A_NARROW_MUTEX_D192DV128[0], L0A_NARROW_MUTEX_D192DV128[1]),
    (L0A_NARROW_MUTEX_D192DV128[2], L0A_NARROW_MUTEX_D192DV128[3]),
]
L0C_ACC_DVRES_ADDRS = {w: _L0C_DVRES[w]["acc"]["addrs"] for w in (192, 256)}
L0C_DXV_DVRES_ADDRS = {
    w: [a + 32768 for a in L0C_ACC_DVRES_ADDRS[w]] for w in (192, 256)
}
L0C_DV_DVRES_ADDRS = {w: _L0C_DVRES[w]["dv"]["addrs"][0] for w in (192, 256)}
# 尾块地址/mutex 铺满全档：make_l0c_dv_tail 在 kernel 里无条件调用，非 DVRES
# 档也需要合法键（d_align 是 trace 期常量，缺键会退化成 dict 闭包捕获而报
# INVALID_TYPE）。回退指到该档默认 dv 槽、不挂 mutex——这些档从不解引用
# dv_tail，声明会被剪掉，永不生效。
L0C_DV_DVRES_TAIL_ADDR = {
    w: L0C_DV_DVRES_ADDRS[w] + 128 * 128 * 4
    if w in (192, 256)
    else _L0C[w]["dv"]["addrs"][0]
    for w in _TIERS
}
L0C_DV_DVRES_MUTEX = {
    w: _L0C_DVRES[w]["dv"]["mutex"] if w in (192, 256) else None for w in _TIERS
}
# 整宽视图基址 = 专属段起点（N128+Ntail 物理连续）；同上铺满全档，非 DVRES
# 档回退指默认 dv 槽，声明会被剪掉，永不生效。
L0C_DV_DVRES_FULL_ADDR = {
    w: L0C_DV_DVRES_ADDRS[w] if w in (192, 256) else _L0C[w]["dv"]["addrs"][0]
    for w in _TIERS
}
# D192/Dv128 档独立 L1 图（与普通 192 档不同 tiling key，互斥使用，地址重叠
# 无害）：Q 双槽免 MM4 重装 + dO/V 按 dv=128 定宽。ds/p 仍用跨档 CV mutex。
_L1_D192DV128 = _build_l1_d192dv128(_CUBE_POOL[192], _L1[192])
L1_Q_ADDRS_D192DV128 = _L1_D192DV128["q"]["addrs"]
L1_Q_MUTEX_D192DV128 = _L1_D192DV128["q"]["mutex"]
L1_DO_ADDRS_D192DV128 = _L1_D192DV128["do"]["addrs"]
L1_DO_MUTEX_D192DV128 = _L1_D192DV128["do"]["mutex"]
L1_K_ADDRS_D192DV128 = _L1_D192DV128["k"]["addrs"]
MTX_L1_K_D192DV128 = _L1_D192DV128["k"]["mutex"]
L1_KND_ADDRS_D192DV128 = _L1_D192DV128["k_nd"]["addrs"]
MTX_L1_K_ND_D192DV128 = _L1_D192DV128["k_nd"]["mutex"]
L1_V_ADDR_D192DV128 = _L1_D192DV128["v"]["addrs"][0]
MTX_L1_V_D192DV128 = _L1_D192DV128["v"]["mutex"]
L1_DS_ADDR_D192DV128 = _L1_D192DV128["ds"]["addrs"][0]
L1_P_ADDR_D192DV128 = _L1_D192DV128["p"]["addrs"][0]
# D192/Dv128 档 dQ N128 两跳中转槽（Phase 2d）：UB 主图尾部窗口
# （main._cur = UB_HEAD_RESERVE+309504 = 313600，sink 基址 0x5E000 = 385024，
# 窗口 71.4KB）放 [128,128] fp32 = 64KB 单槽。fix(L0C→槽) 把 acc 槽的
# 释放从「GM 原子往返」缩到「片内搬运时长」；槽→GM atomicAdd 交给实测
# 全空闲（ratio 0.00）的 cube MTE3 管，GM 往返不再上 acc→MMAD 链。
# 槽自身 mutex 串行化 fix(k+1) 与 store(k)（等在 UB 槽链，不在 acc 链）。
# 仅 dv128 档引用，其余档剪枝。
_DQ_STAGE_UB = _Arena(
    "UB dqstage d192dv128",
    _UB_BYTES,
    _CUBE_POOL[192],
    base=UB_HEAD_RESERVE + 309504,
)
# 槽 id 跨 tiling key 复用 dv_res 的 30 号（仅 (192,192) key 的
# mm4_dv_resident 活，dv128 key 内死；dq_stage 在 (192,192) key 内剪枝，
# 单 kernel 内 id 单射即正确——与 2c 窄环复用 l0a/acc_ring 同一手法）。
_DQ_STAGE_BUF_D192DV128 = _DQ_STAGE_UB.buf(
    "dq_stage", 128 * 128 * 4, ids=[_L0C_DVRES[192]["dv"]["mutex"][0]]
)
UB_DQ_STAGE_ADDR_D192DV128 = _DQ_STAGE_BUF_D192DV128["addrs"][0]
UB_DQ_STAGE_MUTEX_D192DV128 = _DQ_STAGE_BUF_D192DV128["mutex"][0]
_UB = {w: _build_ub(w, _VEC_POOL[w]) for w in _TIERS}
L1_Q_ADDRS = _addrs(_L1, "q")
L1_Q_MUTEX = _mutex(_L1, "q")
L1_DO_ADDRS = _addrs(_L1, "do")
L1_DO_MUTEX = _mutex(_L1, "do")
L1_K_ADDRS = _addrs(_L1, "k")
MTX_L1_K = _mutex(_L1, "k")
L1_KND_ADDRS = _addrs(_L1, "k_nd")
MTX_L1_K_ND = _mutex(_L1, "k_nd")
L1_V_ADDR = _addr(_L1, "v")
MTX_L1_V = _mutex(_L1, "v")
L1_DS_ADDR = _addr(_L1, "ds")
L1_P_ADDR = _addr(_L1, "p")
MTX_L1_DS = list(_CV_MTX["ds"])
MTX_L1_P = list(_CV_MTX["p"])
MTX_L1_DS_T = list(_CV_MTX["ds_t"])
MTX_L1_P_T = list(_CV_MTX["p_t"])
L0AB_ADDRS = _addrs(_L0AB, "l0a")
MTX_L0A = _mutex(_L0AB, "l0a")
MTX_L0B = _mutex(_L0AB, "l0b")
L0C_ACC_ADDRS = _addrs(_L0C, "acc")
L0C_DXV_ADDRS = {w: [a + 32768 for a in addrs] for w, addrs in L0C_ACC_ADDRS.items()}
L0C_ACC_MUTEX = _mutex(_L0C, "acc")
UB_MM1_0, UB_MM1_1, UB_MM1_2 = _UB[HEAD_DIM_ALIGN]["mm1"]["addrs"]
UB_MM2_0, UB_MM2_1, UB_MM2_2 = _UB[HEAD_DIM_ALIGN]["mm2"]["addrs"]
MTX_MM1_RES = list(_CV_MTX["mm1_res"])
MTX_MM2_RES = list(_CV_MTX["mm2_res"])
UB_Y_ADDRS = _addrs(_UB, "y")
UB_DY_ADDRS = _addrs(_UB, "dy")
UB_DS_ADDRS = _addrs(_UB, "ds_out")
UB_P_ADDRS = _addrs(_UB, "p_out")
UB_SFMG_ADDRS = _addrs(_UB, "sfmg")
UB_LSE_ADDRS = _addrs(_UB, "lse")
UB_FRONT_SFMG = _addrs(_UB, "front_sfmg")
MTX_UB_DS = _flat(_UB, "ds_out")
MTX_UB_P = _flat(_UB, "p_out")
MTX_UB_Y = _flat(_UB, "y")
MTX_UB_DY = _flat(_UB, "dy")
MTX_UB_SFMG = _flat(_UB, "sfmg")
MTX_UB_LSE = _flat(_UB, "lse")
MTX_UB_FRONT_SFMG = _flat(_UB, "front_sfmg")
UB_DROP_BITS_ADDRS = _addrs(_UB, "drop_bits")
UB_DROP_IDX_ADDRS = _addrs(_UB, "drop_idx")
UB_DROP_HIGH_ADDRS = _addrs(_UB, "drop_high")
MTX_UB_DROP = _flat(_UB, "drop_bits")
L0C_DK_ADDRS = _addrs(_L0C, "dk")
L0C_DV_ADDRS = _addrs(_L0C, "dv")
L0C_DK_MUTEX = _mutex(_L0C, "dk")
L0C_DV_MUTEX = _mutex(_L0C, "dv")

UB_PRE_ZERO = _UB[HEAD_DIM_ALIGN]["zero"]["addrs"][0]
MTX_UB_ZERO = _flat(_UB, "zero")
POST_F32_ADDRS = _addrs(_UB, "f32")
POST_F16_ADDRS = _addrs(_UB, "f16")
MTX_UB_POST_F32 = _flat(_UB, "f32")
MTX_UB_POST_F16 = _flat(_UB, "f16")
# Split dQ workspace post aliases (d_align=192 split-dq key): c0 [rows,128] f32/f16
# at post slot base, c1 [rows,64] at +64KB f32 / +32KB f16 inside the same slot.
SPLIT_C0_F32_ADDRS = POST_F32_ADDRS[192]
SPLIT_C1_F32_ADDRS = [a + 65536 for a in POST_F32_ADDRS[192]]
SPLIT_C0_F16_ADDRS = POST_F16_ADDRS[192]
SPLIT_C1_F16_ADDRS = [a + 32768 for a in POST_F16_ADDRS[192]]
PIPE_POST_F32_ADDRS = _addrs(_UB, "pipe_f32")
PIPE_POST_F16_ADDRS = _addrs(_UB, "pipe_f16")
# Sink partial staging uses its own 3 slots above the maximum front extent
# (0x05E000), no longer aliasing the P ring (that alias let V's 512B partial
# write race MTE3's in-flight p_copy read on the shared slot). Post reduce
# still reuses the fp32/fp16 post ping-pong buffers after dq/dk/dv are written.
SINK_PART_ADDRS = _addrs(_UB, "sink_part")
MTX_UB_SINK_PART = _flat(_UB, "sink_part")
SINK_ACC_ADDRS = _addrs(_UB, "sink_acc")
MTX_UB_SINK_ACC = _flat(_UB, "sink_acc")
# sink_acc placement is tier-independent (fixed base + fixed placement order),
# so one module-level address serves every d_align tier (pypto-safe, like UB_PRE_ZERO).
UB_SINK_ACC_ADDR = _UB[_TIERS[0]]["sink_acc"]["addrs"][0]
SINK_ROW_POST_ADDRS = POST_F16_ADDRS
MTX_UB_SINK_ROW_POST = MTX_UB_POST_F16
SINK_RED_POST_ADDRS = POST_F32_ADDRS
MTX_UB_SINK_RED_POST = MTX_UB_POST_F32


def describe_layout(tier=HEAD_DIM_ALIGN):
    arenas = []
    for group in (_L1, _L0AB, _L0C, _UB):
        arenas.extend(group[tier]["_arenas"])
    return "\n\n".join((a.describe() for a in arenas))


def audit_mutex(tier=HEAD_DIM_ALIGN):
    return _CUBE_POOL[tier].report() + "\n\n" + _VEC_POOL[tier].report()
