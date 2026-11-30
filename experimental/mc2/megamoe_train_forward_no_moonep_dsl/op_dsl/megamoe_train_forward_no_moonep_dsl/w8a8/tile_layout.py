"""L1 layouts for W8A8 operands and UB activation slots."""

from dataclasses import dataclass

from ..common.geometry import ceil_div


# Shared layout

# Adapted from Huawei Technologies' mega_moe_gmm_common.h / QGMM MX, 2026.
# CANN Open Software License Agreement Version 2.0; see LICENSE.


@dataclass(frozen=True)
class SharedL1Layout:
    problem_m: int
    problem_k: int

    def __post_init__(self):
        if self.problem_m < 1 or self.problem_k < 256 or self.problem_k % 64:
            raise ValueError("shared path requires positive M and K aligned to 64")

    @property
    def geometry(self):
        # SelectBlockMmadTilingConfig uses the WHOLE problem M, not the last
        # scheduler tile's tail. GMM1 selects using N256 before concat halves.
        if self.problem_m >= 256 or self.problem_k <= 256:
            return 256, 256, 512
        m = ceil_div(self.problem_m, 16) * 16
        data = (m + 256) * 256
        sa, sb = m * 8, 256 * 8
        units = 2 if 2 * (data + sa + sb) <= 262144 and 2 * max(sa, sb) <= 65536 else 1
        k = units * 256
        factor = min(
            (262144 - data * units) // ((sa + sb) * units),
            65536 // (sa * units),
            65536 // (sb * units),
            max(1, self.problem_k // k),
            127,
        )
        scale_k = factor * k
        if k > 256 or ceil_div(self.problem_k, scale_k) < ceil_div(self.problem_k, 512):
            return m, k, scale_k
        return 256, 256, 512

    @property
    def block_m(self):
        return self.geometry[0]

    @property
    def tile_k(self):
        return self.geometry[1]

    @property
    def scale_k(self):
        return self.geometry[2]

    @property
    def a_bytes(self):
        return self.block_m * self.tile_k

    @property
    def b_bytes(self):
        # GMM1 is two N128 halves; GMM2 is plain N256. Both occupy N256.
        return 256 * self.tile_k

    @property
    def sa_bytes(self):
        return self.block_m * (self.scale_k // 32)

    @property
    def sb_bytes(self):
        return 256 * (self.scale_k // 32)

    @property
    def a_offsets(self):
        return (0, 262144)

    @property
    def b_offsets(self):
        return tuple(p + self.a_bytes for p in self.a_offsets)

    @property
    def sa_offsets(self):
        return tuple(p + self.b_bytes for p in self.b_offsets)

    @property
    def sb_offsets(self):
        return tuple(p + self.sa_bytes for p in self.sa_offsets)
