"""Symmetric window and rank-private scratch for the BF16 fixed-owner forward."""

from ..common.geometry import META_WORDS, Region, align, ceil_div, routed_wave_groups
from .route_layout import make_route_layouts


class W16Layout:
    precision = "w16a16"

    def __init__(self, config):
        self.config = config
        self.regions = {}
        c = config
        t, r, e, h, i = c.max_tokens, c.ranks, c.local_experts, c.hidden, c.intermediate
        self.groups = routed_wave_groups(h, i, c.cores)
        self.g2_groups = ceil_div(c.receive_capacity_rows, 256) + e - 1
        self.ring_rows = (
            4 * self.groups * 256 if self.g2_groups > 4 * self.groups else 0
        )
        self.stage_rows = self.ring_rows or self.g2_groups * 256
        self.ready_stride = ceil_div(r * t, 256) * 16
        self.shared_stride = ceil_div(c.tokens, 256) * 16
        self.dispatch, self.send, self.extra_send = make_route_layouts(c)
        self.records_per_worker = min(
            ceil_div(t * c.topk, 2 * c.cores), ceil_div(r * t, c.cores)
        )
        self.record_weight_offset = self.dispatch.weight_offset
        self.record_bytes = self.dispatch.record_bytes
        self.route_slot_bytes = self.dispatch.route_slot_bytes
        self.peer_bytes = self._reserve(
            {
                "comm.count_slots": e * r * 512,
                "comm.indices": e * r * self.route_slot_bytes,
                "comm.records": t * self.record_bytes,
                "comm.combined": t * c.topk * h * 2,
                "comm.rank_flags": 2 * r * 64,
            }
        )
        # Independent rings have independent last readers: ACT releases A,
        # G2 releases activation, and the token sender releases Z.
        ready_bytes = e * self.ready_stride * 4
        self.local_bytes = self._reserve(
            {
                "state.role_sequences": c.cores * 3 * 64,
                "state.input_ready": c.cores * 64,
                "state.subgroup_sync": c.cores * 5 * 64,
                "state.peer_tables": 4 * r * 8,
                "workspace.prefix_backup": c.cores * align(e * r * 4, 64),
                "workspace.counts": c.cores * align(e * 4, 64),
                "workspace.counts_ready": c.cores * 64,
                "workspace.dispatch_ready": ready_bytes,
                "workspace.activation_ready": ready_bytes,
                "workspace.native_gmm1_epoch": self.stage_rows
                // 256
                * (2 * i // 256)
                * 64,
                "workspace.native_gmm1_rows": self.stage_rows // 256 * 64,
                "workspace.native_gmm2_rows": self.g2_groups * 64,
                "workspace.native_c_alln": self.g2_groups * 64,
                "workspace.native_c_issued": c.cores * 64,
                "workspace.dispatch_directory": r * c.tokens * 4,
                "workspace.dispatch_completed": c.cores * 64,
                "workspace.dispatch_records": c.cores
                * self.records_per_worker
                * self.record_bytes,
                "workspace.hidden": self.stage_rows * h * 2,
                "workspace.metadata": align(c.receive_capacity_rows, 256)
                * META_WORDS
                * 4,
                "workspace.activation": self.stage_rows * i * 2,
                "workspace.gmm2": self.stage_rows * h * 2,
                "workspace.shared_activation": c.shared_experts * c.tokens * i * 2,
                "workspace.shared_output": c.shared_experts * t * h * 2,
                "workspace.shared_activation_ready": c.shared_experts
                * self.shared_stride
                * 4,
                "workspace.shared_output_ready": c.shared_experts
                * self.shared_stride
                * 4,
            }
        )

    @property
    def initial_state_bytes(self):
        return self.regions["state.peer_tables"].offset

    def _reserve(self, sizes):
        offset = 0
        for name, size in sizes.items():
            self.regions[name] = Region(offset, size)
            offset = align(offset + size, 512)
        return offset
