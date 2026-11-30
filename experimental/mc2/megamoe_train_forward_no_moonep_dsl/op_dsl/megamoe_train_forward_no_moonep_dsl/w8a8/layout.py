"""Fixed-owner UBMEM geometry for the native A8W8 waves."""

from ..common.geometry import Region, align, ceil_div, routed_wave_groups
from ..routing.layout import (
    COMBINE_UB_BASE,
    DispatchLayout,
    InputLayout,
    UnpermuteLayout,
    combine_slot_bytes,
)


class FixedOwnerLayout:
    precision = "w8a8"

    def __init__(self, c):
        self.config = c
        self.regions = {}
        self.peer_bytes = 0
        self.local_bytes = 0
        r, e, t, h, i = c.ranks, c.local_experts, c.max_tokens, c.hidden, c.intermediate
        self.groups = routed_wave_groups(h, i, c.cores)
        self.g2_groups = ceil_div(c.receive_capacity_rows, 256) + e - 1
        self.ring_rows = (
            4 * self.groups * 256 if self.g2_groups > 4 * self.groups else 0
        )
        self.stage_rows = self.ring_rows or self.g2_groups * 256
        self.ready_stride_bytes = ceil_div(r * t, 256) * 64
        self.shared_stride_bytes = ceil_div(t, 256) * 64

        self.dispatch = DispatchLayout(
            c.tokens,
            h,
            e,
            c.index_bytes,
            align(t * c.index_bytes, 32),
            ub_bytes=COMBINE_UB_BASE,
            ranks=r,
            topk=c.topk,
        )
        self.record_bytes = self.dispatch.record_bytes
        self.record_weight_offset = self.dispatch.weight_offset
        combine_slot_bytes(h)
        UnpermuteLayout(h, ceil_div(c.tokens, 2 * c.cores), topk=c.topk)
        base, remainder = divmod(c.experts, c.cores)
        self.send = self.input_layout(max(1, base))
        self.extra_send = self.input_layout(base + 1) if remainder else self.send

        # Cache misses always use the existing source-window read. Limit the
        # disjoint writer partitions to the normal source-token budget.
        self.records_per_worker = min(
            ceil_div(t * c.topk, 2 * c.cores), ceil_div(r * t, c.cores)
        )

        peer = {
            "comm.count_slots": e * r * 512,
            "comm.indices": e * r * self.dispatch.route_slot_bytes,
            "comm.records": t * self.record_bytes,
            "comm.combined": t * c.topk * h * 2,
            "comm.rank_flags": 2 * r * 64,
        }
        self._reserve(peer, "peer_bytes")
        n1 = 2 * i // 256
        local = {
            "state.role_sequences": c.cores * 3 * 64,
            "state.input_ready": c.cores * 64,
            "state.subgroup_sync": c.cores * 5 * 64,
            "state.peer_tables": 4 * r * 8,
            "workspace.dispatched": self.stage_rows * h,
            "workspace.dispatch_scales": self.stage_rows * (h // 32),
            "workspace.quant": self.stage_rows * i,
            "workspace.quant_scales": self.stage_rows * (i // 32),
            "workspace.metadata": align(c.receive_capacity_rows, 256) * 32,
            "workspace.counts": c.cores * align(e * 4, 64),
            "workspace.prefix_backup": c.cores * align(e * r * 4, 64),
            "workspace.counts_ready": c.cores * 64,
            "workspace.activation_ready": e * self.ready_stride_bytes,
            "workspace.dispatch_ready": e * self.ready_stride_bytes,
            "workspace.native_gmm1_epoch": (self.stage_rows // 256) * n1 * 64,
            "workspace.native_gmm1_rows": (self.stage_rows // 256) * 64,
            "workspace.native_gmm2_rows": self.g2_groups * 64,
            "workspace.native_c_issued": c.cores * 64,
            "workspace.native_c_alln": self.g2_groups * 64,
            "workspace.dispatch_directory": r * c.tokens * 4,
            "workspace.dispatch_completed": c.cores * 64,
            "workspace.dispatch_records": c.cores
            * self.records_per_worker
            * self.record_bytes,
            "workspace.gmm2": self.stage_rows * h * 2,
            "workspace.shared_quant": c.shared_experts * c.tokens * i,
            "workspace.shared_scales": c.shared_experts * c.tokens * (i // 32),
            "workspace.shared_output": c.shared_experts * c.tokens * h * 2,
            "workspace.shared_activation_ready": c.shared_experts
            * self.shared_stride_bytes,
            "workspace.shared_output_ready": c.shared_experts
            * self.shared_stride_bytes,
        }
        self._reserve(local, "local_bytes")

    @property
    def initial_state_bytes(self):
        return self.regions["state.peer_tables"].offset

    def _reserve(self, sizes, arena):
        offset = 0
        for name, size in sizes.items():
            self.regions[name] = Region(offset, size)
            offset = align(offset + size, 512)
        setattr(self, arena, offset)

    def input_layout(self, owned):
        c = self.config
        return InputLayout(
            c.tokens,
            c.hidden,
            c.local_experts,
            c.cores,
            owned,
            1,
            self.dispatch,
            ranks=c.ranks,
            topk=c.topk,
        )
