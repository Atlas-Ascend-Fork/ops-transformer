"""Fixed-owner forward configuration and schedule thresholds."""

from dataclasses import dataclass

from .geometry import SIMT_UB_BYTES, TILE_N


@dataclass(frozen=True)
class FixedOwnerConfig:
    tokens: int
    hidden: int
    intermediate: int
    local_experts: int
    ranks: int = 8
    topk: int = 6
    shared_experts: int = 1
    mode: int = 1  # Serialized in existing provider manifests.
    max_tokens: int | None = None
    cores: int = 32

    @classmethod
    def validate_hidden(cls, hidden):
        if not 256 <= hidden <= 8192 or hidden % 64:
            raise ValueError("hidden must be in [256,8192], aligned to 64")

    def __post_init__(self):
        fields = (
            "tokens",
            "hidden",
            "intermediate",
            "local_experts",
            "ranks",
            "topk",
            "shared_experts",
            "mode",
            "cores",
        )
        if any(type(getattr(self, name)) is not int for name in fields):
            raise TypeError(
                "training dimensions and attributes must be Python integers"
            )
        if self.max_tokens is None:
            object.__setattr__(self, "max_tokens", self.tokens)
        if type(self.max_tokens) is not int:
            raise TypeError("max_tokens must be a Python integer")
        if not 1 <= self.tokens <= self.max_tokens:
            raise ValueError("require 1 <= tokens <= max_tokens")
        if not 2 <= self.ranks <= 1024:
            raise ValueError("ranks must be in [2, 1024]")
        if not 1 <= self.local_experts <= 1024 or self.experts > 2048:
            raise ValueError(
                "local experts must be in [1,1024] and global experts <= 2048"
            )
        if not 1 <= self.topk <= min(32, self.experts):
            raise ValueError("topk must be in [1, min(32, global experts)]")
        if not 0 <= self.shared_experts <= 4:
            raise ValueError("require shared_experts in [0,4]")
        self.validate_hidden(self.hidden)
        if not 256 <= self.intermediate <= 4096 or self.intermediate % 128:
            raise ValueError("intermediate must be in [256,4096], aligned to 128")
        if not 1 <= self.cores <= 64:
            raise ValueError("cores must be in [1,64]")
        if self.max_tokens * self.topk > 2**31 - 1:
            raise ValueError("flattened token/top-k indices must fit signed int32")
        if self.mode != 1 or self.hidden % 256 or self.intermediate % 256:
            raise ValueError("fixed-owner mode1 requires H and I aligned to 256")
        if self.max_tokens >= 2**24 or self.receive_capacity_rows >= 2**31:
            raise ValueError(
                "route counts or native flattened prefixes exceed their integer format"
            )

    @property
    def experts(self):
        return self.ranks * self.local_experts

    @property
    def index_bytes(self):
        return 2 if self.max_tokens * self.topk <= 32768 else 4

    @property
    def receive_capacity_rows(self):
        # A token supplies at most one row to each local expert.
        return self.ranks * self.max_tokens * min(self.topk, self.local_experts)


LARGE_TOKEN_BATCH = 4096
LOCAL_UNPERMUTE_ROWS = 16


def local_unpermute_enabled(config):
    batch_bytes = 2 * LOCAL_UNPERMUTE_ROWS * TILE_N * 2 * (config.topk + 2)
    return (
        config.shared_experts == 1
        and config.tokens >= LARGE_TOKEN_BATCH
        and config.hidden % TILE_N == 0
        and batch_bytes <= SIMT_UB_BYTES
    )


def shared_input_group_ready(config):
    return config.shared_experts > 0 and config.tokens >= LARGE_TOKEN_BATCH
