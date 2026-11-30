"""UB layouts for route input, Dispatch, Combine and Unpermute.

Derived from the CANN Open Software licensed MegaMoE implementation.
"""

from dataclasses import dataclass

from ..common.geometry import META_WORDS, SIMT_UB_BYTES, UB_BYTES, align, ceil_div


# AIV1 can return to Dispatch with one or two MTE3 writes outstanding.
COMBINE_UB_BASE = 180224
COMBINE_SLOTS = 2


def combine_slot_bytes(hidden):
    size = hidden * 2
    if size <= 0 or size % 32 or COMBINE_UB_BASE % 32:
        raise ValueError(
            "BF16 token slots require positive 32-byte aligned DMA extents"
        )
    if COMBINE_UB_BASE + COMBINE_SLOTS * size > SIMT_UB_BYTES:
        raise ValueError("AIV1 token slots exceed SIMT UB capacity")
    return size


@dataclass(frozen=True)
class UnpermuteLayout:
    hidden: int
    core_tokens: int
    ub_bytes: int = UB_BYTES
    topk: int = 6

    def __post_init__(self):
        if self.hidden <= 0 or self.hidden % 64 or self.core_tokens <= 0:
            raise ValueError(
                "unpermute requires H aligned to 64 and nonempty core work"
            )
        if self.total_bytes > self.ub_bytes:
            raise ValueError("unpermute buffers exceed the hybrid UB budget")

    @property
    def input_count(self):
        batch = min(8192 // self.topk, self.core_tokens)
        # Slot and batch counts follow the native tiling budget, including its reserved FP32 extent.
        reserved_bytes = align(batch * self.topk * 4, 32)
        budget = max(0, self.ub_bytes - reserved_bytes - self.hidden * 6)
        return max(2, min(6, budget // (self.hidden * 6), batch * (self.topk + 1)))

    @property
    def batch_tokens(self):
        base = 8192 // self.topk
        batch = min(base, self.core_tokens)
        if base < self.core_tokens:
            fixed = (self.input_count + 1) * self.hidden * 6
            expanded = min(
                (self.ub_bytes - fixed - 64) // (self.topk * 4), self.core_tokens
            )
            batch = max(batch, expanded)
        return batch

    @property
    def accum_offset(self):
        return (self.input_count + 1) * self.hidden * 2

    @property
    def accum_end(self):
        return self.accum_offset + self.hidden * 4

    @property
    def total_bytes(self):
        return self.accum_end + align(self.batch_tokens * self.topk * 4, 32)


@dataclass(frozen=True)
class DispatchLayout:
    tokens: int
    hidden: int
    experts: int
    index_bytes: int
    route_slot_bytes: int
    ub_bytes: int = UB_BYTES
    ranks: int = 8
    topk: int = 6

    def __post_init__(self):
        if (
            self.tokens <= 0
            or self.hidden <= 0
            or self.hidden % 64
            or self.experts <= 0
        ):
            raise ValueError("Dispatch requires positive T/E and H aligned to 64")
        if self.total_bytes > self.ub_bytes:
            raise ValueError("native minimum Dispatch buffers exceed available UB")

    @property
    def token_bytes(self):
        return align(self.hidden, 256)

    @property
    def scale_bytes(self):
        return align(ceil_div(self.hidden, 32), 32)

    @property
    def weight_offset(self):
        return self.token_bytes + self.scale_bytes

    @property
    def record_bytes(self):
        # Each top-k entry carries one float32 weight and one cache-writer flag.
        return self.weight_offset + align(self.topk * 5, 32)

    @property
    def prefix_bytes(self):
        return align(self.experts * self.ranks * 4, 32)

    @property
    def expert_count_bytes(self):
        return align(self.experts * 4, 32)

    @property
    def buffer_config(self):
        total = align(self.tokens, 256)
        batch = min(total, 12288)
        fixed = self.prefix_bytes + self.expert_count_bytes
        slot = self.record_bytes + META_WORDS * 4
        budget = max(0, self.ub_bytes - fixed - batch * self.index_bytes)
        buffers = max(2, min(6, budget // slot))
        if batch < self.tokens:
            budget = max(0, self.ub_bytes - fixed - buffers * slot)
            expanded = min((budget // self.index_bytes // 256) * 256, total)
            batch = max(batch, expanded)
        return buffers, batch

    @property
    def buffer_count(self):
        return self.buffer_config[0]

    @property
    def route_items_per_batch(self):
        return self.buffer_config[1]

    @property
    def route_batch_offset(self):
        return self.prefix_bytes

    @property
    def copy_base(self):
        return self.route_batch_offset + align(
            self.route_items_per_batch * self.index_bytes, 32
        )

    @property
    def copy_offsets(self):
        return tuple(
            self.copy_base + slot * self.record_bytes
            for slot in range(self.buffer_count)
        )

    @property
    def expert_count_offset(self):
        return self.copy_base + self.buffer_count * self.record_bytes

    @property
    def metadata_base(self):
        return self.expert_count_offset + self.expert_count_bytes

    @property
    def metadata_offsets(self):
        return tuple(
            self.metadata_base + slot * META_WORDS * 4
            for slot in range(self.buffer_count)
        )

    @property
    def total_bytes(self):
        return self.metadata_base + self.buffer_count * META_WORDS * 4


@dataclass(frozen=True)
class InputLayout:
    tokens: int
    hidden: int
    experts: int
    cores: int
    owned_experts: int
    reset_flag_elements: int
    dispatch: DispatchLayout
    gmm1_status_elements: int = 0
    ub_bytes: int = UB_BYTES
    ranks: int = 8
    topk: int = 6

    def __post_init__(self):
        if self.cores <= 0 or self.owned_experts < 0:
            raise ValueError(
                "positive core count and nonnegative expert ownership required"
            )
        if min(self.reset_flag_elements, self.gmm1_status_elements) < 0:
            raise ValueError("reset extents must be nonnegative")
        if self.owned_experts > ceil_div(self.experts * self.ranks, self.cores):
            raise ValueError("ownership exceeds native balanced expert range")
        if self.total_bytes > self.ub_bytes:
            raise ValueError("native input preparation buffers exceed available UB")

    @property
    def tile_tokens(self):
        return max(
            1,
            min(
                ceil_div(512, self.dispatch.scale_bytes),
                ceil_div(self.tokens, self.cores * 2),
            ),
        )

    @property
    def stage_bytes(self):
        return align(self.tile_tokens * self.dispatch.record_bytes, 512)

    @property
    def reset_capacity(self):
        extent = max(self.reset_flag_elements, self.gmm1_status_elements)
        return min(ceil_div(extent, self.cores * 2), 2048)

    @property
    def reset_bytes(self):
        return align(self.reset_capacity, 8) * 4

    @property
    def count_bytes(self):
        return align(ceil_div(self.experts * self.ranks, self.cores) * 4, 32)

    @property
    def fixed_bytes(self):
        return self.reset_bytes + 2 * self.stage_bytes + self.count_bytes

    def slot_bytes_for(self, batch):
        return batch // 8 + align(
            ceil_div(batch + self.topk - 1, self.topk) * self.dispatch.index_bytes, 32
        )

    @property
    def buffer_config(self):
        total = self.tokens * self.topk
        batch = min(align(total, 256), 10240)
        width = self.dispatch.index_bytes
        budget = max(0, self.ub_bytes - self.fixed_bytes - batch * (4 + width))
        buffers = min(6, budget // self.slot_bytes_for(batch))
        pushes = ceil_div(total, batch) * self.owned_experts
        if pushes > 0:
            buffers = min(buffers, pushes)
        buffers = max(2, buffers)
        if batch < total:
            budget = max(
                0, self.ub_bytes - self.fixed_bytes - buffers * (32 + 2 * width)
            )
            denominator = (
                (4 + width) * 8 + buffers + ceil_div(buffers * width * 8, self.topk)
            )
            expanded = min((budget * 8 // denominator // 256) * 256, align(total, 256))
            batch = max(batch, expanded)
        return buffers, batch

    @property
    def buffer_count(self):
        return self.buffer_config[0]

    @property
    def batch_items(self):
        return self.buffer_config[1]

    @property
    def batch_count(self):
        return ceil_div(self.tokens * self.topk, self.batch_items)

    @property
    def index_offset(self):
        return self.batch_items * 4

    @property
    def reset_offset(self):
        return self.index_offset + self.batch_items * self.dispatch.index_bytes

    @property
    def stage_offsets(self):
        start = self.reset_offset + self.reset_bytes
        return start, start + self.stage_bytes

    @property
    def ring_offset(self):
        return self.stage_offsets[1] + self.stage_bytes

    @property
    def route_slot_bytes(self):
        return self.slot_bytes_for(self.batch_items)

    @property
    def selected_offsets(self):
        return tuple(
            self.ring_offset + i * self.route_slot_bytes + self.batch_items // 8
            for i in range(self.buffer_count)
        )

    @property
    def count_offset(self):
        return self.ring_offset + self.buffer_count * self.route_slot_bytes

    @property
    def total_bytes(self):
        return self.count_offset + self.count_bytes
