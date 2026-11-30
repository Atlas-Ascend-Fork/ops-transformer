"""W8A8 shared and routed scale residency.

Derived from the CANN Open Software licensed MegaMoE implementation.
"""

from ..common.geometry import TILE_M, TILE_N, ceil_div
from .tile_layout import SharedL1Layout


class RoutedResidentScaleLayout(SharedL1Layout):
    @property
    def geometry(self):
        rows, columns = TILE_M, TILE_N
        tile_k = 256  # Routed A/B data tiles keep two K128 MMAD steps.
        free_bytes = 262144 - (rows + columns) * tile_k
        groups = min(free_bytes // (rows + columns), 65536 // rows, 65536 // columns)
        window_tiles = min(ceil_div(self.problem_k, tile_k), groups * 32 // tile_k)
        return rows, tile_k, window_tiles * tile_k
