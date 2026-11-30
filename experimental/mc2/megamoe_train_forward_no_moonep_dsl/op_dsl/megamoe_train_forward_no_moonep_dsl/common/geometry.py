"""Tile dimensions, memory budgets and alignment helpers."""

from dataclasses import dataclass
from math import gcd, lcm


# Layout

TILE_M = 256
TILE_N = 256
SWIZZLE_GROUP_ROWS = 3
META_WORDS = 8  # native INT32_PER_256B: one 32-byte route record
WEIGHT_INDEX = 3
CACHELINE_WORDS = 16  # native INT_CACHELINE: 64 bytes, not 64 int32 words


def ceil_div(n, d):
    return (n + d - 1) // d


def m_groups_per_wave(hidden_dim: int, h: int, aic_num: int) -> int:
    """hidden_dim is native GMM1 N=2I, not I."""
    if min(hidden_dim, h, aic_num) <= 0:
        raise ValueError("dimensions and core count must be positive")
    return max(
        ceil_div(4 * aic_num, ceil_div(hidden_dim, 256)),
        ceil_div(aic_num, ceil_div(h, 256)),
    )


def routed_wave_groups(hidden: int, intermediate: int, cores: int) -> int:
    """Round the minimum routed work up to whole G1 and G2 core rounds."""
    n1 = ceil_div(2 * intermediate, TILE_N)
    n2 = ceil_div(hidden, TILE_N)
    minimum = m_groups_per_wave(2 * intermediate, hidden, cores)
    quantum = lcm(cores // gcd(cores, n1), cores // gcd(cores, n2))
    return ceil_div(minimum, quantum) * quantum


# Dispatch layout

# Adapted from Huawei Technologies' CalcDispatchBufferConfig and
# MegaMoe::DispatchBuffInit, 2026. CANN Open Software License Agreement
# Version 2.0; see LICENSE.


def align(n, unit):
    return ceil_div(n, unit) * unit


# Gm layout

# Adapted from Huawei Technologies' mega_moe_gm_layout.h, 2026.
# CANN Open Software License Agreement Version 2.0; see LICENSE.


@dataclass(frozen=True)
class Region:
    offset: int
    size: int


UB_BYTES = 256 * 1024
SIMT_UB_BYTES = 216 * 1024
