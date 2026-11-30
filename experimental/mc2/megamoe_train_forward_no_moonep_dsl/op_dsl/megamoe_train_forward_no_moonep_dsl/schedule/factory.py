"""Bind the fixed-owner layout to its static native argument contract."""

from ..common.config import (
    LARGE_TOKEN_BATCH,
    local_unpermute_enabled,
    shared_input_group_ready,
)
from ..common.geometry import SWIZZLE_GROUP_ROWS, TILE_M
from ..w16a16.forward import make_w16_forward
from ..w8a8.forward import make_fixed_forward
from ..w8a8.layout import FixedOwnerLayout


class FixedOwnerSchedule:
    def __init__(self, layout, packed, activation_clamp):
        c = layout.config
        self.layout = layout
        self.packed = packed
        self.activation_clamp = activation_clamp
        self.shared_stride = (
            layout.shared_stride_bytes // 4 if packed else layout.shared_stride
        )
        self.ready_stride = (
            layout.ready_stride_bytes // 4 if packed else layout.ready_stride
        )
        self.dual_aiv_input = c.tokens >= LARGE_TOKEN_BATCH
        self.group_ready = packed and shared_input_group_ready(c)
        self.input_groups = (c.tokens + TILE_M - 1) // TILE_M
        self.input_teams = min(c.cores, SWIZZLE_GROUP_ROWS)
        self.owned, self.extra = divmod(c.experts, c.cores)
        self.local_unpermute = local_unpermute_enabled(c)
        self.shared_unpermute_teams = c.shared_experts > 0 and self.dual_aiv_input


def make_fixed_owner_forward(layout, *, activation_clamp=10.0):
    schedule = FixedOwnerSchedule(
        layout, layout.precision == FixedOwnerLayout.precision, activation_clamp
    )
    launch = make_fixed_forward if schedule.packed else make_w16_forward
    return launch(layout, schedule)
