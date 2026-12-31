# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import os
import weakref
from dataclasses import dataclass
from typing import Callable, Optional, Tuple, Union

import torch
import torch.distributed as dist
from torch.library import impl
from torch import _check as _torch_check

from cann_ops_transformer.op_builder import OpBuilder, get_as_library


_ENGRAM_DTYPE_TO_INT = {
    torch.float16: 5,
    torch.float32: 6,
    torch.bfloat16: 15,
    torch.float8_e5m2: 23,
    torch.float8_e4m3fn: 24,
}
_ENGRAM_INT_TO_DTYPE = {v: k for k, v in _ENGRAM_DTYPE_TO_INT.items()}
_ENGRAM_SF_DTYPES = (torch.float32, torch.float8_e8m0fnu)
_ENGRAM_GRAD_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MOE_EP_METADATA_FIELDS = 4
_MOE_COMM_ALG_AUTO = "auto"
_MOE_COMM_ALG_CLOS_ONLY = "clos_only"
_MOE_COMM_ALGS = (_MOE_COMM_ALG_AUTO, _MOE_COMM_ALG_CLOS_ONLY)
_MOE_CLOS_ONLY_MIN_WORLD_SIZE = 2

_ENGRAM_DEFAULT_RANKS_PER_SUPERNODE = 128
_ENGRAM_SLOT_WORDS = 8  # One 32-byte slot holds eight int32 words.
_MOE_EP_METADATA_ALIGN_ELEMENTS = 128  # 512 bytes, int32 elements


def _moe_ep_scale_width(hidden: int, dtype: torch.dtype) -> int:
    if dtype == torch.float32:
        return (int(hidden) + 127) // 128
    return ((int(hidden) + 31) // 32 + 1) // 2 * 2


def _validate_moe_ep_fp8_input(x: Tuple[torch.Tensor, torch.Tensor]) -> None:
    x_main, x_scales = x
    torch._check(
        x_main.dtype in (torch.float8_e4m3fn, torch.float8_e5m2),
        lambda: (
            f"FP8 x must be float8_e4m3fn or float8_e5m2, but got {x_main.dtype}."
        ),
    )
    torch._check(
        x_main.dim() == 2,
        lambda: f"FP8 x must be 2D, but got {x_main.dim()}D.",
    )
    torch._check(
        x_main.is_contiguous(),
        lambda: "FP8 x must be contiguous.",
    )
    torch._check(
        x_scales.dtype in (torch.float32, torch.float8_e8m0fnu, torch.uint8),
        lambda: (
            "FP8 scales must be float32, float8_e8m0fnu or uint8 "
            f"(one e8m0 scale per byte), but got {x_scales.dtype}."
        ),
    )
    torch._check(
        x_scales.dim() == 2,
        lambda: f"FP8 scales must be 2D, but got {x_scales.dim()}D.",
    )
    torch._check(
        x_scales.is_contiguous(),
        lambda: "FP8 scales must be contiguous.",
    )
    torch._check(
        x_main.device == x_scales.device,
        lambda: (
            "FP8 x and scales must be on the same device, "
            f"but got {x_main.device} and {x_scales.device}."
        ),
    )
    torch._check(
        x_main.shape[0] == x_scales.shape[0],
        lambda: (
            "FP8 x and scales token counts must match, "
            f"but got {x_main.shape[0]} and {x_scales.shape[0]}."
        ),
    )
    expected_scale_width = _moe_ep_scale_width(x_main.shape[1], x_scales.dtype)
    torch._check(
        x_scales.shape[1] == expected_scale_width,
        lambda: (
            "FP8 scales width must be "
            f"{expected_scale_width} for hidden={x_main.shape[1]} "
            f"and dtype={x_scales.dtype}, but got {x_scales.shape[1]}."
        ),
    )


def _metadata_buffer_layout(capacity: int, ep_world_size: int, route_slots: int):
    torch._check(
        0 <= capacity <= 2147483647,
        lambda: "metadata capacity must be in [0, INT32_MAX]",
    )
    torch._check(
        2 <= ep_world_size <= 1024, lambda: "ep_world_size must be in [2, 1024]"
    )
    torch._check(
        0 <= route_slots <= 2147483647,
        lambda: "metadata route_slots must be in [0, INT32_MAX]",
    )
    align = _MOE_EP_METADATA_ALIGN_ELEMENTS
    rank_offsets_offset = (
        (capacity * _MOE_EP_METADATA_FIELDS + align - 1) // align * align
    )
    local_index_offset = (
        rank_offsets_offset + (ep_world_size + 1 + align - 1) // align * align
    )
    slot_ends_offset = local_index_offset + (route_slots + align - 1) // align * align
    column_elements = (capacity + align - 1) // align * align
    total = slot_ends_offset + 4 * column_elements
    return rank_offsets_offset, total


def _metadata_buffer_views(
    buffer: torch.Tensor,
    capacity: int,
    ep_world_size: int,
    route_slots: int,
):
    rank_offsets_offset, total = _metadata_buffer_layout(
        capacity, ep_world_size, route_slots
    )
    torch._check(
        buffer.dtype == torch.int32 and buffer.dim() == 1 and buffer.numel() == total,
        lambda: "metadata buffer must have the full packed int32 shape",
    )
    torch._check(
        buffer.is_contiguous() and buffer.storage_offset() == 0,
        lambda: "metadata buffer must be a full contiguous allocation",
    )
    return (
        buffer[: capacity * _MOE_EP_METADATA_FIELDS].view(
            capacity, _MOE_EP_METADATA_FIELDS
        ),
        buffer[rank_offsets_offset : rank_offsets_offset + ep_world_size + 1],
    )


def _checked_handle_metadata_buffer(
    handle,
    capacity: int,
    ep_world_size: int,
    route_slots: int,
    device,
):
    buffer = handle.recv_metadata_buffer
    torch._check(
        buffer is not None,
        lambda: "EPHandle requires packed recv_metadata_buffer",
    )
    rows, offsets = _metadata_buffer_views(
        buffer,
        capacity,
        ep_world_size,
        route_slots,
    )
    torch._check(
        buffer.device == device,
        lambda: "metadata buffer and x must be on the same device",
    )
    for actual, expected in (
        (handle.recv_src_metadata, rows),
        (handle.recv_rank_offsets, offsets),
    ):
        torch._check(
            actual.shape == expected.shape
            and actual.dtype == expected.dtype
            and actual.device == device,
            lambda: "EPHandle metadata views have incompatible shape/dtype/device",
        )
        torch._check(
            actual.is_contiguous(), lambda: "EPHandle metadata views must be contiguous"
        )
        if expected.numel() != 0:
            torch._check(
                actual.data_ptr() == expected.data_ptr(),
                lambda: "EPHandle metadata and offsets must be views of recv_metadata_buffer",
            )
    return buffer


@dataclass
class EngramFetchCtx:
    """Save-for-backward context for engram_fetch_grad.

    Pass this object intact to reuse the direct training run boundaries. A
    context rebuilt from the five public tensors uses the original exchange.
    All ranks in the group must use the same backward calling convention.

    Attributes:
        perm: (T,) int32 — bucket permutation index; backward step 1 reorders grad by this.
        send_counts: (W*8,) int32 — number of indices sent to each rank (padded to 32b alignment);
            the direct path stores the count for peer d at 8*d.
        recv_counts: (W,) int32 — number of indices received from each rank;
            these are raw counts before any backward pre-aggregation.
        recv_local_entry: (R_max,) int32 — received global IDs on the direct path;
            backward step 3 scatter-add aggregates by this.
        num_recv: (1,) int32 — actual number of received rows R (first num_recv are valid).
    """

    perm: torch.Tensor
    send_counts: torch.Tensor
    recv_counts: torch.Tensor
    recv_local_entry: torch.Tensor
    num_recv: torch.Tensor

    # Deliberately not a dataclass field: five-tensor construction and
    # dataclasses.astuple stay compatible. Never share metadata across fetches.
    _runs = None


def _engram_is_direct(rank_size, ranks_per_supernode):
    limit = (
        ranks_per_supernode
        if ranks_per_supernode > 0
        else _ENGRAM_DEFAULT_RANKS_PER_SUPERNODE
    )
    return rank_size <= limit


def _engram_aligned_words(count):
    slot = _ENGRAM_SLOT_WORDS
    return (count + slot - 1) // slot * slot


def _engram_run_words(tokens, ranks, capacity):
    """Mirror GetEngramRunLayout offsets in int32 words, including empty requests."""
    perm_words = _engram_aligned_words(tokens)
    starts_words = perm_words
    send = perm_words + starts_words
    recv = send + ranks * _ENGRAM_SLOT_WORDS
    totals = recv + _engram_aligned_words(ranks)
    entries = totals + _ENGRAM_SLOT_WORDS
    return entries + capacity


class ElasticBufferOpBuilder(OpBuilder):
    """OpBuilder for ElasticBuffer operations"""

    def __init__(self):
        super(ElasticBufferOpBuilder, self).__init__(
            "npu_elastic_buffer", category="mc2"
        )

    def sources(self):
        """Path to C++ source code."""
        return [
            "csrc/mc2/elastic_buffer.cpp",
            "csrc/mc2/moe_shared_jetty_context.cpp",
            "csrc/mc2/moe_shared_jetty_adapter.cpp",
        ]

    def schema(self):
        """PyTorch operator signature."""
        train = (
            "Tensor context, Tensor indices, int hidden_size, "
            "int num_entries, int dtype, Tensor local_storage_addr, "
            "ScalarType sf_dtype, int sf_packs, Tensor sf_table_addr, "
            "int num_max_tokens_per_rank, int comm_buffer_size, int rank_size, "
            "int ranks_per_supernode=0) "
            "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)"
        )
        return [
            "engram_fetch(Tensor context, Tensor indices, int hidden_size, "
            "int num_entries, int dtype, Tensor sf_table, int hybrid_mode) -> (Tensor, Tensor)",
            "engram_fetch_train(" + train,
            "_engram_fetch_train_with_runs(int words, " + train,
            "engram_fetch_wait(Tensor context, Tensor fetched) -> Tensor",
            "engram_fetch_grad(Tensor context, Tensor grad_fetched, Tensor perm, Tensor send_counts, "
            "Tensor recv_counts, Tensor recv_local_entry, Tensor num_recv, int num_entries, "
            "int comm_buffer_size, int num_max_tokens_per_rank, int rank_size, "
            "int ranks_per_supernode=0) "
            "-> (Tensor, Tensor, Tensor)",
        ]

    def register_meta(self):
        """Meta implementation for FakeTensor / torch.compile graph tracing."""

        @impl(get_as_library(), "engram_fetch", "Meta")
        def engram_fetch_meta(
            context,
            indices,
            hidden_size,
            num_entries,
            dtype,
            sf_table,
            hybrid_mode,
        ):
            fetched = torch.empty(
                (indices.size(0), hidden_size),
                dtype=_ENGRAM_INT_TO_DTYPE[dtype],
                device="meta",
            )
            # Mirrors the C++ allocation: a 2D sf_table with num_sf_packs > 0
            # turns the sf mode on, anything else keeps the empty {0} placeholder.
            if sf_table.dim() == 2 and sf_table.size(1) > 0:
                fetched_sf = torch.empty(
                    (indices.size(0), sf_table.size(1)),
                    dtype=sf_table.dtype,
                    device="meta",
                )
            else:
                fetched_sf = torch.empty((0,), dtype=sf_table.dtype, device="meta")
            return fetched, fetched_sf

        @impl(get_as_library(), "engram_fetch_train", "Meta")
        def engram_fetch_train_meta(
            context,
            indices,
            hidden_size,
            num_entries,
            dtype,
            local_storage_addr,
            sf_dtype,
            sf_packs,
            sf_table_addr,
            num_max_tokens_per_rank,
            comm_buffer_size,
            rank_size,
            ranks_per_supernode=0,
            *,
            run_words=None,
        ):
            torch._check(
                sf_packs >= 0,
                lambda: f"sf_packs must be non-negative, got {sf_packs}",
            )
            torch._check(
                sf_dtype in _ENGRAM_SF_DTYPES,
                lambda: (f"sf_dtype must be float32 or float8_e8m0fnu, got {sf_dtype}"),
            )
            _ = (
                context,
                num_entries,
                local_storage_addr,
                sf_table_addr,
                comm_buffer_size,
            )
            num_tokens = indices.size(0)
            torch._check(
                num_tokens <= torch.iinfo(torch.int32).max,
                lambda: f"num_tokens must not exceed INT32_MAX, got {num_tokens}",
            )
            max_r = num_max_tokens_per_rank * rank_size
            direct = _engram_is_direct(rank_size, ranks_per_supernode)
            torch._check(
                0 < max_r <= torch.iinfo(torch.int32).max,
                lambda: "training receive capacity must be in [1, INT32_MAX]",
            )
            perm_words = num_tokens
            if run_words is not None:
                torch._check(
                    direct, lambda: "private Engram context requires the direct path"
                )
                expected = _engram_run_words(num_tokens, rank_size, max_r)
                torch._check(
                    run_words == expected, lambda: "invalid private Engram context size"
                )
                perm_words = run_words
            data_dtype = _ENGRAM_INT_TO_DTYPE[dtype]
            fetched = torch.empty(
                (num_tokens, hidden_size), dtype=data_dtype, device="meta"
            )
            perm = torch.empty((perm_words,), dtype=torch.int32, device="meta")
            send_counts = torch.empty(
                (rank_size * _ENGRAM_SLOT_WORDS,), dtype=torch.int32, device="meta"
            )
            recv_counts = torch.empty((rank_size,), dtype=torch.int32, device="meta")
            recv_local_entry = torch.empty((max_r,), dtype=torch.int32, device="meta")
            num_recv = torch.empty((1,), dtype=torch.int32, device="meta")
            fetched_sf = (
                torch.empty((num_tokens, sf_packs), dtype=sf_dtype, device="meta")
                if sf_packs > 0
                else torch.empty((0,), dtype=sf_dtype, device="meta")
            )
            return (
                fetched,
                fetched_sf,
                perm,
                send_counts,
                recv_counts,
                recv_local_entry,
                num_recv,
            )

        @impl(get_as_library(), "_engram_fetch_train_with_runs", "Meta")
        def engram_fetch_train_runs_meta(words, *args):
            return engram_fetch_train_meta(*args, run_words=words)

        @impl(get_as_library(), "engram_fetch_wait", "Meta")
        def engram_fetch_wait_meta(context, fetched):
            return torch.empty_like(fetched, device="meta")

        @impl(get_as_library(), "engram_fetch_grad", "Meta")
        def engram_fetch_grad_meta(
            context,
            grad_fetched,
            perm,
            send_counts,
            recv_counts,
            recv_local_entry,
            num_recv,
            num_entries,
            comm_buffer_size,
            num_max_tokens_per_rank,
            rank_size,
            ranks_per_supernode=0,
        ):
            # Outputs are NOT narrowed; rows = min(maxR, num_entries) (unique rows never exceed the
            # local table). Caller narrows by num_unique.
            _ = (ranks_per_supernode,)
            num_max_tokens_per_rank = (
                1 if num_max_tokens_per_rank <= 0 else num_max_tokens_per_rank
            )
            max_r = num_max_tokens_per_rank * rank_size
            max_r = min(max_r, num_entries)
            grad_unique = torch.empty(
                (max_r, grad_fetched.size(1)),
                dtype=grad_fetched.dtype,
                device="meta",
            )
            unique_local_entry = torch.empty((max_r,), dtype=torch.int32, device="meta")
            num_unique = torch.empty((1,), dtype=torch.int32, device="meta")
            return (grad_unique, unique_local_entry, num_unique)

    def extra_ldflags(self):
        """Extra link flags for HCCL and ACL libraries."""
        flags = super().extra_ldflags()
        flags.append("-L" + os.path.join(self._cann_path, "lib64"))
        flags.append("-lhcomm")
        flags.append("-lascendcl")
        return flags

    def include_paths(self):
        """Override include paths to ensure CANN headers are prioritized."""
        return [
            os.path.join(self._cann_path, "include"),
            # Package-internal HCOMM headers include public HCOMM headers by
            # basename (for example "hcomm_res_defs.h").
            os.path.join(self._cann_path, "include/hcomm"),
            # hcomm_host_impl.h includes package-internal HCOMM headers as
            # "hcomm/<name>.h".  They are installed below CANN's pkg_inc
            # directory (for example pkg_inc/hcomm/hcomm_res_entity_defs.h).
            os.path.join(self._cann_path, "pkg_inc"),
            os.path.join(self._cann_path, "asc/include"),
            os.path.join(self._cann_path, "asc/include/comm_api"),
            os.path.join(self._torch_npu_path, "include"),
            os.path.join(self._torch_npu_path, "include/third_party/hccl/inc"),
            os.path.join(self._torch_npu_path, "include/third_party/acl/inc"),
            os.path.join(self._package_path, "common"),
        ]


_elastic_buffer_op_builder = ElasticBufferOpBuilder()
_elastic_buffer_op_builder._ensure_initialized()


@impl(get_as_library(), "engram_fetch", "PrivateUse1")
def engram_fetch(
    context,
    indices,
    hidden_size,
    num_entries,
    dtype,
    sf_table,
    hybrid_mode,
):
    op_module = _elastic_buffer_op_builder.load()
    return op_module.ElasticBuffer.engram_fetch(
        context,
        indices,
        hidden_size,
        num_entries,
        dtype,
        sf_table,
        hybrid_mode,
    )


@impl(get_as_library(), "engram_fetch_train", "PrivateUse1")
def engram_fetch_train(
    context,
    indices,
    hidden_size,
    num_entries,
    dtype,
    local_storage_addr,
    sf_dtype,
    sf_packs,
    sf_table_addr,
    num_max_tokens_per_rank,
    comm_buffer_size,
    rank_size,
    ranks_per_supernode=0,
    *,
    perm_words=0,
):
    op_module = _elastic_buffer_op_builder.load()
    return op_module.ElasticBuffer.engram_fetch_train(
        context,
        indices,
        hidden_size,
        num_entries,
        dtype,
        local_storage_addr,
        sf_dtype,
        sf_packs,
        sf_table_addr,
        num_max_tokens_per_rank,
        comm_buffer_size,
        rank_size,
        ranks_per_supernode,
        perm_words,
    )


@impl(get_as_library(), "_engram_fetch_train_with_runs", "PrivateUse1")
def _engram_fetch_train_with_runs(words, *args):
    # Zero selects the public layout in pybind and is invalid on this private entry.
    torch._check(words > 0, lambda: "invalid private Engram context size")
    return engram_fetch_train(*args, perm_words=words)


@impl(get_as_library(), "engram_fetch_wait", "PrivateUse1")
def engram_fetch_wait(context, fetched):
    op_module = _elastic_buffer_op_builder.load()
    return op_module.ElasticBuffer.engram_fetch_wait(context, fetched)


@impl(get_as_library(), "engram_fetch_grad", "PrivateUse1")
def engram_fetch_grad(
    context,
    grad_fetched,
    perm,
    send_counts,
    recv_counts,
    recv_local_entry,
    num_recv,
    num_entries,
    comm_buffer_size,
    num_max_tokens_per_rank,
    rank_size,
    ranks_per_supernode=0,
):
    op_module = _elastic_buffer_op_builder.load()
    return op_module.ElasticBuffer.engram_fetch_grad_op(
        context,
        grad_fetched,
        perm,
        send_counts,
        recv_counts,
        recv_local_entry,
        num_recv,
        num_entries,
        comm_buffer_size,
        num_max_tokens_per_rank,
        rank_size,
        ranks_per_supernode,
    )


def _check_moe_comm_alg(comm_alg: str) -> None:
    torch._check(
        comm_alg in _MOE_COMM_ALGS,
        lambda: f"comm_alg must be 'auto' or 'clos_only', but got {comm_alg!r}.",
    )


def _check_moe_ep_args(
    world_size: int,
    num_max_tokens_per_rank: int,
    hidden: int,
    num_experts: int,
    topk: int,
) -> None:
    torch._check(
        2 <= num_experts <= 2048,
        lambda: f"num_experts only support in [2, 2048], but got {num_experts=}.",
    )
    torch._check(
        1 <= topk <= 32,
        lambda: f"topk only support in [1, 32], but got {topk=}.",
    )
    torch._check(
        2 <= world_size <= 1024,
        lambda: f"world_size must be in [2, 1024], but got {world_size=}.",
    )
    torch._check(
        num_experts % world_size == 0,
        lambda: (
            "num_experts must be divisible by world_size, "
            f"but got {num_experts=} and {world_size=}."
        ),
    )
    torch._check(
        1 <= hidden <= 8192,
        lambda: f"hidden must be in [1, 8192], but got {hidden=}.",
    )
    torch._check(
        1 <= num_max_tokens_per_rank <= 2**32 - 1,
        lambda: (
            "num_max_tokens_per_rank must be in [1, UINT32_MAX], "
            f"but got {num_max_tokens_per_rank=}."
        ),
    )


@dataclass
class EPHandle:
    dst_buffer_slot_idx: torch.Tensor
    recv_src_metadata: torch.Tensor
    recv_rank_offsets: torch.Tensor
    num_recv_tokens_per_rank: torch.Tensor
    num_recv_tokens_per_expert: torch.Tensor
    num_experts: int
    expert_alignment: int
    num_max_tokens_per_rank: int
    topk_idx: torch.Tensor
    route_count: Optional[torch.Tensor] = None
    route_dst_scaleout: Optional[torch.Tensor] = None
    route_scaleout_slot: Optional[torch.Tensor] = None
    recv_metadata_buffer: Optional[torch.Tensor] = (
        None  # owns both views; full packed tensor passed to kernels
    )

    @property
    def num_recv_tokens(self) -> int:
        return int(self.num_recv_tokens_per_rank.sum().item())


@dataclass
class _DispatchArgs:
    x: torch.Tensor
    scales: Optional[torch.Tensor]
    topk_idx: torch.Tensor
    cached_dst_slot_idx: Optional[torch.Tensor]
    cached_route_count: Optional[torch.Tensor]
    cached_route_dst_scaleout: Optional[torch.Tensor]
    cached_route_scaleout_slot: Optional[torch.Tensor]
    cached_recv_src_metadata: Optional[torch.Tensor]
    cached_num_recv_per_rank: Optional[torch.Tensor]
    cached_num_recv_per_expert: Optional[torch.Tensor]
    num_experts: int
    num_max_tokens_per_rank: int
    expert_alignment: int
    do_cpu_sync: bool
    cached_output_capacity: Optional[int]


_moe_epilogue_events = weakref.WeakSet()  # 跨实例登记延后操作，不额外持有强引用。


class _EPEpilogueEvent:
    def __init__(self, owner, keepalive):
        self._owner = owner  # 保留所属Buffer及其运行时资源。
        self._group_name = owner._group_name  # 用于检查同通信组的共享窗口占用。
        self._stream = torch.npu.current_stream()  # 主阶段提交流，wait须使用同一流。
        self._completion = torch.npu.Event()  # 跟踪本流Epilogue的执行完成位置。
        self._completion_recorded = False  # 完成事件是否已记录，不表示设备已执行完成。
        self._attempted = False  # 是否尝试过回调，防止部分提交失败后重试。
        self._callback = None  # 保存延后提交Epilogue及组装结果的回调。
        self._keepalive = keepalive  # 保留输入和中间张量引用，不复制数据。
        self._result = None  # 缓存返回结果，供重复wait复用。

    def current_stream_wait(self):
        torch._check(
            torch.npu.current_stream() == self._stream,
            lambda: "current_stream_wait() must use the MoE launch stream.",
        )
        if self._completion_recorded:
            return self._result
        self._check_not_failed()
        # 回调失败时可能已下发部分任务，保留资源并禁止重复下发。
        self._attempted = True
        self._result = self._callback()
        # 在Epilogue之后记录完成事件，主kernel退出本身不代表通信完成。
        self._completion.record(self._stream)
        self._completion_recorded = True
        return self._result

    def _check_not_failed(self):
        torch._check(
            not self._attempted or self._completion_recorded,
            lambda: (
                "A previous deferred MoE epilogue submission or completion event recording failed. "
                "Resources are retained and this operation cannot be retried."
            ),
        )
        torch._check(
            self._callback is not None or self._completion_recorded,
            lambda: (
                "Deferred MoE operation setup failed before the epilogue callback was ready. "
                "Resources are retained and this operation cannot be retried."
            ),
        )

    def _release(self):
        # 完成后撤销登记并释放内部引用，保留_result供重复wait返回。
        self._owner._moe_epilogue_events.remove(self)
        _moe_epilogue_events.discard(self)
        self._callback = None
        self._keepalive = None
        self._owner = None


class ElasticBuffer:
    """
    ElasticBuffer for distributed Engram storage management and MoE dispatch/combine operations.
    """

    def __init__(
        self,
        group: Optional[torch.distributed.ProcessGroup],
        *,
        num_cpu_bytes: int = 0,
        num_max_tokens_per_rank: Optional[int] = None,
        hidden: Optional[int] = None,
        num_topk: Optional[int] = None,
        with_grad: bool = False,
        explicitly_destroy: bool = False,
        netlayer: str = "auto",
        comm_alg: str = "auto",
        allow_hybrid_mode: int = 0,
    ):
        """
        Initialize the ElasticBuffer.

        Arguments:
            group: the distributed process group. ``None`` selects full-vocab
                local inference without HCCL.
            num_cpu_bytes: the CPU buffer size in bytes (must be 2MB-aligned).
            num_max_tokens_per_rank: maximum MoE dispatch tokens per rank.
            hidden: hidden dimension for MoE dispatch/combine.
            num_topk: top-k value for MoE dispatch/combine.
            with_grad: whether to enable training mode.
            explicitly_destroy: if True, the caller needs to explicitly
                invoke ``destroy`` to release instance resources; if False
                (default), ``destroy`` is invoked automatically when the
                instance is garbage collected. Note that Engram host pinned
                memory is retained in a process-level pool after ``destroy``
                and freed when the process exits (see ``destroy``).
            netlayer: HCCL netlayer selection. ``"auto"`` (default) probes
                every peer starting from the first netlayer onward; a
                non-negative integer string (e.g. "1", "2") builds
                links within the specified netlayer only (every peer must be
                reachable in that layer, otherwise the build fails). A
                specified netlayer that does not exist fails the build
                directly. For multi-rank Engram with allow_hybrid_mode=0,
                explicitly selecting layer "1" enables one shared Jetty per
                AIV for training and sliced inference. Layer 1 must provide
                reciprocal UBC_CTP Clos links to all peers. If coverage is
                incomplete, setup fails without falling back to UB_RTP.
                Auto selection and other layers use per-peer channels.
            comm_alg: MoE communication port mode. ``"auto"`` (default) uses
                both FullMesh and Clos ports available in the topology;
                ``"clos_only"`` uses Clos ports only and disables FullMesh
                ports. All supported EP sizes use the shared-Jetty template
                with 64 Jettys for both dispatch and combine.
                Empty strings are not supported. Clos-only mode requires
                direct topology and rejects UBG (UB_RTP) links for MoE.
                This option does not select the Engram transport.
            allow_hybrid_mode: engram 同轨道通信开关（int，对标 DeepEP）：
                0 = 关闭（默认），1 = 分轨——超节点内直连、跨超节点同号卡轨道两跳，
                拓扑自动探测。训练 world>1024 必须开启。
        """
        if allow_hybrid_mode:
            _torch_check(
                group is not None,
                lambda: "allow_hybrid_mode only supports grouped mode (group != None).",
            )
        torch._check(
            allow_hybrid_mode in (0, 1),
            lambda: f"allow_hybrid_mode must be 0 (off) or 1 (rail-aligned), got {allow_hybrid_mode!r}.",
        )
        moe_args = (num_max_tokens_per_rank, hidden, num_topk)
        self._validate_init_args(group, num_cpu_bytes, moe_args, with_grad)

        torch._check(
            isinstance(netlayer, str)
            and (netlayer == "auto" or (netlayer.isascii() and netlayer.isdigit())),
            lambda: f"netlayer must be 'auto' or a non-negative integer string (e.g. '1', '2'), got {netlayer!r}.",
        )
        self._netlayer = netlayer

        self._group = group
        self._num_cpu_bytes = num_cpu_bytes
        self._with_grad = with_grad
        self._explicitly_destroy = explicitly_destroy
        if group is None:
            self._rank_id = 0
            self._ep_world_size = 1
            self._group_name = None
        else:
            self._rank_id = dist.get_rank(self._group)
            self._ep_world_size = dist.get_world_size(self._group)
            backend = self._group._get_backend(torch.device("npu"))
            self._group_name = backend.get_hccl_comm_name(
                self._rank_id, init_comm=False
            )
            if not self._group_name:
                self._group_name = backend.get_hccl_comm_name(
                    self._rank_id, init_comm=True
                )
            torch._check(
                self._group_name is not None and len(self._group_name) > 0,
                lambda: "HCCL comm name is empty, please check HCCL group initialization.",
            )
        _check_moe_comm_alg(comm_alg)
        torch._check(
            comm_alg != _MOE_COMM_ALG_CLOS_ONLY
            or self._ep_world_size >= _MOE_CLOS_ONLY_MIN_WORLD_SIZE,
            lambda: (
                "clos_only requires at least "
                f"{_MOE_CLOS_ONLY_MIN_WORLD_SIZE} ranks, but got {self._ep_world_size}."
            ),
        )
        self._comm_alg = comm_alg
        self._allow_hybrid_mode = allow_hybrid_mode

        # 感知数经 get_ranks_per_supernode 读出后随算子调用透传
        _elastic_buffer_ops = _elastic_buffer_op_builder.load()
        self._runtime = _elastic_buffer_ops.ElasticBuffer(
            self._group_name,
            self._num_cpu_bytes,
            num_max_tokens_per_rank if num_max_tokens_per_rank is not None else 0,
            self._with_grad,
            self._explicitly_destroy,
            self._netlayer,
            self._comm_alg,
            self._allow_hybrid_mode,
            self._ep_world_size if self._group is not None else 0,
        )
        self._ranks_per_supernode = None

        self._num_max_tokens_per_rank = num_max_tokens_per_rank
        self._hidden = hidden
        self._num_topk = num_topk
        self._host_pinned_counter = None
        self._moe_epilogue_events = []  # 强引用本实例的延后操作，直到完成检查或销毁时回收。
        self._engram_context_tensor = None
        self._engram_hidden_size = None
        self._engram_num_entries = None
        self._engram_dtype = None
        self._engram_sf_dtype = torch.float32
        self._engram_sf_packs = 0
        self._engram_fetch_in_progress = False
        self._engram_storage_ref = None
        self._engram_sf_ref = None
        self._local_storage_addr = None
        self._local_sf_table_addr = None
        self._comm_buffer_size = 0
        self._rank_size = 0
        self._engram_sf = None

    @staticmethod
    def get_engram_storage_size_hint(
        num_entries: int, hidden: int, dtype: torch.dtype = torch.bfloat16
    ) -> int:
        """
        Get the minimum CPU buffer size required for Engram storage.
        The returned value is aligned to 2 MB.

        Arguments:
            num_entries: the number of entries in the Engram storage (must be non-negative).
            hidden: the hidden dimension of each entry (must be positive).
            dtype: the data type, defaults to `torch.bfloat16`.

        Returns:
            num_cpu_bytes: the recommended CPU buffer size in bytes (2 MB-aligned).
        """
        torch._check(
            num_entries >= 0,
            lambda: f"num_entries must be non-negative, got {num_entries}",
        )
        torch._check(
            hidden > 0,
            lambda: f"hidden must be positive, got {hidden}",
        )
        torch._check(
            dtype
            in (
                torch.bfloat16,
                torch.float16,
                torch.float32,
                torch.float8_e4m3fn,
                torch.float8_e5m2,
            ),
            lambda: f"dtype must be bfloat16/float16/float32/float8_e4m3fn/float8_e5m2, got {dtype}",
        )
        _elastic_buffer_ops = _elastic_buffer_op_builder.load()
        return _elastic_buffer_ops.ElasticBuffer.get_engram_storage_size_hint(
            num_entries, hidden, dtype
        )

    @staticmethod
    def get_moe_ep_ccl_buffer_size(
        world_size: int,
        num_max_tokens_per_rank: int,
        hidden: int,
        num_experts: int,
        topk: int,
    ) -> int:
        """返回默认CCL通信buffer大小（MB）。当前dispatch和combine所需的通信buffer
        已由内部按算子参数自动计算并申请，该接口仅返回默认值。
        """
        default_buffer_size = 200
        return default_buffer_size

    @staticmethod
    def _validate_init_args(group, num_cpu_bytes, moe_args, with_grad):
        buffer_alignment = 2 * 1024 * 1024
        _torch_check(
            isinstance(num_cpu_bytes, int) and not isinstance(num_cpu_bytes, bool),
            lambda: (
                f"num_cpu_bytes must be an int, got {type(num_cpu_bytes).__name__}: {num_cpu_bytes!r}."
            ),
        )
        _torch_check(
            (num_cpu_bytes >= 0 and num_cpu_bytes % buffer_alignment == 0),
            lambda: (
                f"num_cpu_bytes must be non-negative and 2MB-aligned, got {num_cpu_bytes=}, "
                f"which is not divisible by {buffer_alignment=}."
            ),
        )
        if group is None:
            _torch_check(
                not with_grad,
                lambda: "group=None supports full-vocab local inference only; with_grad=True is rejected.",
            )
            _torch_check(
                all(value is None for value in moe_args),
                lambda: (
                    "group=None does not support MoE dispatch/combine; "
                    "num_max_tokens_per_rank, hidden and num_topk must be None."
                ),
            )
            return
        if with_grad:
            num_max_tokens_per_rank = moe_args[0]
            _torch_check(
                isinstance(num_max_tokens_per_rank, int)
                and not isinstance(num_max_tokens_per_rank, bool)
                and num_max_tokens_per_rank > 0,
                lambda: (
                    "num_max_tokens_per_rank must be a positive int when with_grad=True, "
                    f"got {type(num_max_tokens_per_rank).__name__}: {num_max_tokens_per_rank!r}."
                ),
            )
        else:
            moe_arg_names = ("num_max_tokens_per_rank", "hidden", "num_topk")
            missing_args = [
                name for name, val in zip(moe_arg_names, moe_args) if val is None
            ]
            _torch_check(
                len(missing_args) == 0 or len(missing_args) == len(moe_args),
                lambda: (
                    "num_max_tokens_per_rank, hidden and num_topk "
                    "must be specified together for MoE dispatch/combine, "
                    f"missing: {', '.join(missing_args)}."
                ),
            )

    def engram_write(
        self,
        storage: torch.Tensor,
        sf: Optional[torch.Tensor] = None,
        *,
        zero_copy: Optional[bool] = None,
    ) -> None:
        """
        Write data to the Engram storage of ElasticBuffer.

        Arguments:
            storage: the CPU tensor to write (must be 2D, contiguous; bf16/fp16/fp32 without sf,
                fp8_e4m3fn/fp8_e5m2 with sf).
            sf: optional scaling factor table for FP8 quantization (GPU tensor,
                shape [num_entries, num_sf_packs]). When provided, engram_fetch
                will return a fetched_sf tensor alongside fetched data.
            zero_copy: whether to map storage host memory in place. The parameter
                is keyword-only. Inference defaults to False; training defaults to
                True and rejects False. Mapping failure is a hard error.

        Returns:
            None

        Note: barrier(with_device_sync=True) is called before and after write internally.
            In training mode (with_grad=True), the memory of `storage` is mapped directly
            as the Engram storage (zero-copy, no data copy): `storage` must stay alive and
            keep its address for the lifetime of this buffer, and in-place updates of
            `storage` are visible to subsequent engram_fetch calls. The host memory of
            `storage` must be pinned (e.g. allocated via `storage.pin_memory()` or
            `torch.empty(..., pin_memory=True)`); plain (non-pinned) CPU memory is not
            supported by the driver's host-register path.
        """
        _torch_check(
            zero_copy is None or isinstance(zero_copy, bool),
            lambda: (
                f"zero_copy must be a boolean or None, got {type(zero_copy).__name__}: "
                f"{zero_copy!r}."
            ),
        )
        effective_zero_copy = zero_copy if zero_copy is not None else self._with_grad
        if self._with_grad:
            _torch_check(
                effective_zero_copy,
                lambda: "with_grad=True always maps storage directly; zero_copy=False is rejected.",
            )
        torch._check(
            storage.is_cpu,
            lambda: f"storage must be on CPU, got device: {storage.device}",
        )
        if self._with_grad:
            torch._check(
                storage.is_pinned(),
                lambda: (
                    "engram_write in with_grad mode maps storage host memory directly and "
                    "requires pinned memory (e.g. storage.pin_memory() or "
                    "torch.empty(..., pin_memory=True)), got a non-pinned CPU tensor"
                ),
            )
        torch._check(
            storage.dim() == 2,
            lambda: f"storage must be 2D, got dimensions: {storage.dim()}",
        )
        torch._check(storage.is_contiguous(), lambda: "storage must be contiguous")
        if sf is not None:
            torch._check(
                storage.dtype in (torch.float8_e4m3fn, torch.float8_e5m2),
                lambda: f"storage dtype must be float8_e4m3fn/float8_e5m2 when sf is provided, got: {storage.dtype}",
            )
        else:
            torch._check(
                storage.dtype in (torch.bfloat16, torch.float16, torch.float32),
                lambda: f"storage dtype must be bfloat16/float16/float32 when sf is not provided, "
                f"got: {storage.dtype}",
            )
        torch._check(
            storage.size(1) > 0,
            lambda: f"storage second dimension must be positive, got: {storage.size(1)}",
        )
        if self._with_grad:
            torch._check(
                storage.numel() > 0,
                lambda: "engram_write in with_grad mode requires a non-empty storage",
            )
        if sf is not None:
            torch._check(
                sf.dim() == 2,
                lambda: f"sf must be 2D, got dimensions: {sf.dim()}",
            )
            torch._check(
                sf.is_contiguous(),
                lambda: "sf must be contiguous",
            )
            torch._check(
                sf.size(1) > 0,
                lambda: f"sf second dimension must be positive, got: {sf.size(1)}",
            )
            if self._with_grad:
                torch._check(
                    sf.is_cpu,
                    lambda: f"sf must be on CPU in with_grad mode, got device: {sf.device}",
                )
                torch._check(
                    sf.is_pinned(),
                    lambda: (
                        "engram_write in with_grad mode maps sf host memory directly and "
                        "requires pinned memory (e.g. sf.pin_memory() or "
                        "torch.empty(..., pin_memory=True)), got a non-pinned CPU tensor"
                    ),
                )
                torch._check(
                    sf.size(0) == storage.size(0),
                    lambda: f"sf dim0 ({sf.size(0)}) must match storage dim0 "
                    f"({storage.size(0)}) in with_grad mode, sf must be the per-rank table",
                )
            else:
                expected_sf_rows = (
                    storage.size(0)
                    if self._group is None
                    else storage.size(0) * self._ep_world_size
                )
                torch._check(
                    sf.size(0) == expected_sf_rows,
                    lambda: (
                        f"inference sf dim0 ({sf.size(0)}) must match the full-vocab rows "
                        f"({expected_sf_rows}); sliced mode uses storage dim0 "
                        f"({storage.size(0)}) * world_size ({self._ep_world_size}), and local mode uses "
                        f"storage dim0 ({storage.size(0)})"
                    ),
                )
                torch._check(
                    sf.device.type == torch.device("npu").type,
                    lambda: f"inference sf must be on NPU, got device: {sf.device}",
                )
            torch._check(
                sf.dtype in _ENGRAM_SF_DTYPES,
                lambda: f"sf dtype must be one of {_ENGRAM_SF_DTYPES}, got: {sf.dtype}",
            )
        self._runtime.engram_write(storage, sf, effective_zero_copy)
        if effective_zero_copy:
            self._engram_storage_ref = storage
            if self._with_grad and sf is not None:
                self._engram_sf_ref = sf
        self._engram_context_tensor = self._runtime.get_context_tensor()
        self._engram_hidden_size = storage.size(1)
        self._engram_num_entries = storage.size(0)
        self._engram_dtype = storage.dtype
        self._engram_sf = sf
        self._engram_sf_dtype = sf.dtype if sf is not None else torch.float32
        self._engram_sf_packs = sf.size(1) if sf is not None else 0
        self._local_storage_addr = self._runtime.get_local_storage_addr()
        if self._with_grad and sf is not None:
            self._local_sf_table_addr = self._runtime.get_local_sf_table_addr()
        self._comm_buffer_size = self._runtime.get_comm_buffer_size()
        self._rank_size = self._runtime.get_rank_size()
        if self._group is not None:
            # 建链后缓存为纯属性：图捕获下 forward 不触 pybind（dynamo 无法 trace，会断图）
            self._ranks_per_supernode = self._runtime.get_ranks_per_supernode()

    def engram_fetch(self, indices: torch.Tensor) -> Callable:
        """
        Fetch Engram data from remote ranks via RDMA.

        Arguments:
            indices: the indices of entries to fetch (must be 1D NPU tensor with dtype=int32).

        Returns:
            wait_callable: a callable that returns the fetched tensor when invoked.
            When scaling factors were provided in engram_write, the callable returns
            (fetched_tensor, fetched_sf). Otherwise returns fetched_tensor only.
            In training mode (with_grad=True), the callable appends EngramFetchCtx
            to the outputs: (fetched_tensor, ctx) or (fetched_tensor, fetched_sf, ctx).
            The original one-dimensional permutation and counts include duplicates.
        """
        self._check_engram_fetch_ready(indices)
        self._engram_fetch_in_progress = True
        context = self._engram_context_tensor
        sf = self._engram_sf

        if self._with_grad:
            has_sf = sf is not None
            sf_table_addr = torch.empty(0, device=indices.device)
            if has_sf:
                sf_table_addr = self._local_sf_table_addr
            sf_dtype = self._engram_sf_dtype
            sf_packs = self._engram_sf_packs
            ranks_per_node = self._get_ranks_per_supernode_attr()
            # Match the default direct domain in DeriveRailDispatchInfo.
            direct = _engram_is_direct(self._rank_size, ranks_per_node)
            train = torch.ops.cann_ops_transformer.engram_fetch_train
            prefix = ()
            if direct:
                train = torch.ops.cann_ops_transformer._engram_fetch_train_with_runs
                capacity = self._num_max_tokens_per_rank * self._rank_size
                prefix = (
                    _engram_run_words(indices.size(0), self._rank_size, capacity),
                )
            (
                fetched,
                fetched_sf,
                perm,
                send_counts,
                recv_counts,
                recv_local_entry,
                num_recv,
            ) = train(
                *prefix,
                context,
                indices,
                self._engram_hidden_size,
                self._engram_num_entries,
                _ENGRAM_DTYPE_TO_INT[self._engram_dtype],
                self._local_storage_addr,
                sf_dtype,
                sf_packs,
                sf_table_addr,
                self._num_max_tokens_per_rank,
                self._comm_buffer_size,
                self._rank_size,
                ranks_per_node,
            )
            ctx = EngramFetchCtx(
                perm=perm.narrow(0, 0, indices.size(0)) if direct else perm,
                send_counts=send_counts,
                recv_counts=recv_counts,
                recv_local_entry=recv_local_entry,
                num_recv=num_recv,
            )
            if direct:
                ctx._runs = perm

            def _wait_train():
                self._engram_fetch_in_progress = False
                if has_sf:
                    return fetched, fetched_sf, ctx
                return fetched, ctx

            return _wait_train

        fetched, fetched_sf = torch.ops.cann_ops_transformer.engram_fetch(
            context,
            indices,
            self._engram_hidden_size,
            self._engram_num_entries,
            _ENGRAM_DTYPE_TO_INT[self._engram_dtype],
            sf if sf is not None else torch.empty(0, device=indices.device),
            self._allow_hybrid_mode,
        )

        def _wait():
            result = torch.ops.cann_ops_transformer.engram_fetch_wait(context, fetched)
            self._engram_fetch_in_progress = False
            if sf is not None:
                return result, fetched_sf
            return result

        return _wait

    def barrier(
        self, use_comm_stream: bool = True, with_cpu_sync: bool = False
    ) -> None:
        """
        Perform an NPU-level barrier across all ranks, optionally with CPU synchronization.

        Args:
            use_comm_stream: whether to dispatch the barrier on the dedicated comm stream
                (otherwise on the current compute stream).
            with_cpu_sync: whether to call `aclrtSynchronizeDevice` before and after the barrier
                to fully drain the device.
        """
        torch._check(
            self._group is not None,
            lambda: "barrier() is not supported when group=None; local mode has no communication domain.",
        )
        self._runtime.engram_barrier(use_comm_stream, with_cpu_sync)

    def engram_fetch_grad(
        self, grad_fetched: torch.Tensor, fetch_ctx: EngramFetchCtx
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Backward: launch fused kernel aclnnEngramFetchGrad.

        Returns:
            (grad_unique, unique_local_entry):
                grad_unique (K, H) grad_fetched.type
                unique_local_entry (K,) int32 — 1D sparse index。
        """
        self._check_engram_fetch_grad(grad_fetched, fetch_ctx)
        runs = getattr(fetch_ctx, "_runs", None)
        grad_unique_full, unique_local_entry_full, num_unique = (
            torch.ops.cann_ops_transformer.engram_fetch_grad(
                self._engram_context_tensor,
                grad_fetched,
                fetch_ctx.perm if runs is None else runs,
                fetch_ctx.send_counts,
                fetch_ctx.recv_counts,
                fetch_ctx.recv_local_entry,
                fetch_ctx.num_recv,
                self._engram_num_entries,
                self._comm_buffer_size,
                self._num_max_tokens_per_rank,
                self._rank_size,
                self._get_ranks_per_supernode_attr(),
            )
        )
        # Narrow to actualK rows outside the graph (.item() syncs; not graph-safe).
        actual_k = int(num_unique.item())
        max_r = self._num_max_tokens_per_rank * self._rank_size
        if actual_k < max_r:
            grad_unique = grad_unique_full.narrow(0, 0, actual_k)
            unique_local_entry = unique_local_entry_full.narrow(0, 0, actual_k)
        else:
            grad_unique = grad_unique_full
            unique_local_entry = unique_local_entry_full
        return grad_unique, unique_local_entry

    def _get_ranks_per_supernode_attr(self) -> int:
        """0 = 未感知（tiling 按 128 兼容）；未建链不缓存，等建链后再取。"""
        if self._ranks_per_supernode is None:
            if self._group is None or not self._runtime.engram_context_initialized():
                return 0
            self._ranks_per_supernode = self._runtime.get_ranks_per_supernode()
        return self._ranks_per_supernode

    def dispatch(
        self,
        x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        *,
        topk_idx: Optional[torch.Tensor] = None,
        topk_weights: Optional[torch.Tensor] = None,
        handle: Optional[EPHandle] = None,
        num_experts: Optional[int] = None,
        num_max_tokens_per_rank: Optional[int] = None,
        expert_alignment: Optional[int] = None,
        do_cpu_sync: Optional[bool] = None,
        async_with_compute_stream: bool = False,
    ) -> Union[
        Tuple[
            Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
            Optional[torch.Tensor],
            Optional[torch.Tensor],
            EPHandle,
        ],
        _EPEpilogueEvent,
    ]:
        self._ensure_moe_config()
        self._check_moe_epilogue_events(async_with_compute_stream)
        torch._check(
            isinstance(x, torch.Tensor)
            or (
                isinstance(x, tuple)
                and len(x) == 2
                and all(isinstance(t, torch.Tensor) for t in x)
            ),
            lambda: f"x must be a tensor or a tuple of two tensors, but got {type(x).__name__}.",
        )
        if isinstance(x, tuple):
            _validate_moe_ep_fp8_input(x)
        else:
            torch._check(
                x.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2),
                lambda: (
                    "FP8 x must be passed as an (x, scales) tuple, "
                    f"but got a plain {x.dtype} tensor."
                ),
            )
        torch._check(
            topk_idx is None or isinstance(topk_idx, torch.Tensor),
            lambda: f"topk_idx must be a tensor or None, but got {type(topk_idx).__name__}.",
        )
        torch._check(
            topk_weights is None or isinstance(topk_weights, torch.Tensor),
            lambda: f"topk_weights must be a tensor or None, but got {type(topk_weights).__name__}.",
        )
        torch._check(
            handle is None or isinstance(handle, EPHandle),
            lambda: f"handle must be an EPHandle or None, but got {type(handle).__name__}.",
        )
        if expert_alignment is not None:
            torch._check(
                isinstance(expert_alignment, int)
                and not isinstance(expert_alignment, bool),
                lambda: (
                    f"expert_alignment must be an integer, but got {type(expert_alignment).__name__}."
                ),
            )
            torch._check(
                expert_alignment == 1,
                lambda: (
                    f"expert_alignment only supports 1, but got {expert_alignment}."
                ),
            )
        if do_cpu_sync is not None:
            torch._check(
                isinstance(do_cpu_sync, bool),
                lambda: (
                    f"do_cpu_sync must be a boolean, but got {type(do_cpu_sync).__name__}."
                ),
            )
        args = self._prepare_dispatch_args(
            x,
            topk_idx,
            topk_weights,
            handle,
            num_experts,
            num_max_tokens_per_rank,
            expert_alignment,
            do_cpu_sync,
        )
        torch._check(
            args.x.shape[1] == self._hidden,
            lambda: f"x hidden must equal configured hidden, got {args.x.shape[1]} and {self._hidden}",
        )
        torch._check(
            args.topk_idx.shape[1] == self._num_topk,
            lambda: (
                "topk_idx topk must equal configured num_topk, "
                f"got {args.topk_idx.shape[1]} and {self._num_topk}"
            ),
        )
        _check_moe_ep_args(
            self._ep_world_size,
            args.num_max_tokens_per_rank,
            args.x.shape[1],
            args.num_experts,
            args.topk_idx.shape[1],
        )
        hp_addr = self._prepare_host_counter(args.do_cpu_sync)
        event = self._reserve_moe_epilogue(
            async_with_compute_stream, (args, topk_weights, handle)
        )
        (
            num_recv_per_rank,
            num_recv_per_expert,
            dst_slot,
            route_count,
            route_dst_scaleout,
            route_scaleout_slot,
        ) = self._runtime.moe_ep_dispatch(
            args.x,
            args.topk_idx,
            topk_weights,
            args.scales,
            args.cached_dst_slot_idx,
            args.cached_route_count,
            args.cached_route_dst_scaleout,
            args.cached_route_scaleout_slot,
            self._ep_world_size,
            self._rank_id,
            args.num_experts,
            args.num_max_tokens_per_rank,
            args.expert_alignment,
            args.do_cpu_sync,
            hp_addr,
        )
        if args.cached_output_capacity is not None:
            # cache 模式 kernel 跳过路由计算，输出直接复用 handle 携带的上一步值
            num_recv_per_rank = args.cached_num_recv_per_rank
            num_recv_per_expert = args.cached_num_recv_per_expert
            dst_slot = args.cached_dst_slot_idx

        if event is not None:
            # 回调建立前先保留主阶段输出，后续分配失败时仍能保护其生命周期。
            event._keepalive += (
                num_recv_per_rank,
                num_recv_per_expert,
                dst_slot,
                route_count,
                route_dst_scaleout,
                route_scaleout_slot,
            )
        # count等待和输出分配仍在dispatch内完成，仅延后Epilogue及结果组装。
        actual_a = self._get_dispatch_recv_count(args)
        recv_x, recv_src_meta, recv_topk_weights, recv_scales = (
            self._allocate_dispatch_outputs(args, actual_a, topk_weights)
        )

        def epilogue():
            outputs = self._runtime.moe_ep_dispatch_epilogue(
                args.x,
                args.topk_idx,
                num_recv_per_rank,
                num_recv_per_expert,
                args.cached_recv_src_metadata,
                self._ep_world_size,
                self._rank_id,
                args.num_experts,
                args.num_max_tokens_per_rank,
                recv_x,
                recv_src_meta,
                recv_topk_weights,
                recv_scales,
            )
            output_x, output_meta, output_weights, output_scales = outputs
            output_x = (
                (output_x, output_scales) if output_scales is not None else output_x
            )
            new_handle = self._make_dispatch_handle(
                args,
                dst_slot,
                output_meta,
                actual_a,
                num_recv_per_rank,
                num_recv_per_expert,
                route_count,
                route_dst_scaleout,
                route_scaleout_slot,
            )
            return output_x, None, output_weights, new_handle

        if event is not None:
            # 闭包保留输出等参数，调用wait时才提交Epilogue。
            event._callback = epilogue
            return event
        return epilogue()

    def combine(
        self,
        x: torch.Tensor,
        handle: EPHandle,
        *,
        topk_weights: Optional[torch.Tensor] = None,
        bias: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], None] = None,
        async_with_compute_stream: bool = False,
        allow_multiple_reduction: bool = False,
    ) -> Union[Tuple[torch.Tensor, Optional[torch.Tensor]], _EPEpilogueEvent]:
        """Combine expert outputs for the dispatch recorded in handle.

        All ranks must pass the same allow_multiple_reduction value for each combine
        call (default False). True supports DIRECT and HYBRID with comm_alg="auto"
        and sufficient unified buffer (UB) space. Unsupported configurations,
        including comm_alg="clos_only", raise an error without falling back to the default path.

        With True, each rank uses the original dispatch handle to reduce its expert
        outputs to one partial per contributing token. Local sums use the input
        dtype (FP16 or BF16), then partials are accumulated in FP32. The different
        addition order and intermediate rounding can change results. A local sum
        can overflow even when the final sum would be representable.
        """
        self._ensure_moe_config()
        torch._check(
            isinstance(allow_multiple_reduction, bool),
            lambda: "allow_multiple_reduction must be a boolean.",
        )
        self._check_moe_epilogue_events(async_with_compute_stream)
        torch._check(
            isinstance(x, torch.Tensor),
            lambda: f"x must be a tensor, but got {type(x).__name__}.",
        )
        torch._check(
            isinstance(handle, EPHandle),
            lambda: f"handle must be an EPHandle, but got {type(handle).__name__}.",
        )
        torch._check(
            topk_weights is None or isinstance(topk_weights, torch.Tensor),
            lambda: f"topk_weights must be a tensor or None, but got {type(topk_weights).__name__}.",
        )
        torch._check(
            bias is None or isinstance(bias, (torch.Tensor, tuple)),
            lambda: f"bias must be a tensor, a tuple, or None, but got {type(bias).__name__}.",
        )
        num_recv_tokens_per_rank = (
            handle.num_recv_tokens_per_rank if allow_multiple_reduction else None
        )
        if allow_multiple_reduction:
            torch._check(
                isinstance(num_recv_tokens_per_rank, torch.Tensor)
                and num_recv_tokens_per_rank.dtype == torch.int32
                and num_recv_tokens_per_rank.device == x.device
                and num_recv_tokens_per_rank.shape == (self._ep_world_size,),
                lambda: "num_recv_tokens_per_rank must be an int32 tensor of shape (ep_world_size,) on x.device.",
            )
        bias_0, bias_1 = self._unpack_bias(bias)
        torch._check(
            ((bias_0 is None) and (bias_1 is None)),
            lambda: ("bias is not supported, please set bias to None."),
        )

        num_tokens = handle.topk_idx.shape[0]
        hidden = x.shape[1]
        topk = handle.topk_idx.shape[1]
        _check_moe_ep_args(
            self._ep_world_size,
            handle.num_max_tokens_per_rank,
            hidden,
            handle.num_experts,
            topk,
        )
        combined_x = torch.empty((num_tokens, hidden), dtype=x.dtype, device=x.device)
        combined_topk_weights = (
            None
            if topk_weights is None
            else torch.empty((num_tokens, topk), dtype=torch.float32, device=x.device)
        )
        metadata = _checked_handle_metadata_buffer(
            handle,
            x.shape[0],
            self._ep_world_size,
            handle.topk_idx.numel(),
            x.device,
        )
        if allow_multiple_reduction:
            self._runtime.check_moe_local_reduce_topology(
                self._ep_world_size,
                handle.num_max_tokens_per_rank,
                hidden,
                handle.num_experts,
                topk,
            )
            # URMA may read a singleton directly until the epilogue drains the channel.
            # Retain the actual contiguous source instead of a temporary inside the operator.
            if self._ep_world_size >= topk:
                x = x.contiguous()
        event = self._reserve_moe_epilogue(
            async_with_compute_stream,
            # Combine退出后发送输入仍可能被访问，保留到完成检查后回收。
            (
                x,
                handle,
                metadata,
                num_recv_tokens_per_rank,
                topk_weights,
                combined_x,
                combined_topk_weights,
            ),
        )
        self._runtime.moe_ep_combine(
            x,
            handle.topk_idx,
            metadata,
            handle.num_recv_tokens_per_expert,
            topk_weights,
            self._ep_world_size,
            self._rank_id,
            handle.num_experts,
            handle.num_max_tokens_per_rank,
            num_recv_tokens_per_rank,
            allow_multiple_reduction,
        )

        def epilogue():
            return self._runtime.moe_ep_combine_epilogue(
                x,
                handle.topk_idx,
                metadata,
                topk_weights,
                self._ep_world_size,
                self._rank_id,
                handle.num_experts,
                handle.num_max_tokens_per_rank,
                combined_x,
                combined_topk_weights,
                allow_multiple_reduction,
            )

        if event is not None:
            # 保留回调，将Combine主阶段与Epilogue之间的插入点交给调用者。
            event._callback = epilogue
            return event
        return epilogue()

    def destroy(self) -> None:
        """
        Destroy the ElasticBuffer instance and release its resources.

        Note: the Engram host pinned memory (including self-allocated pinned
        memory and the registration mapping of caller-provided zero-copy
        storage) is registered into the HCCL engine context and cannot be
        unregistered. After ``destroy``, it is retained in a process-level
        pool keyed by the communication domain and freed when the process
        exits; the caller's storage memory itself is never freed. Rebuilding
        an ElasticBuffer on the same group reuses the pooled memory:
        self-allocated rebuild must not exceed the first-built size, and
        zero-copy rebuild must use the same storage address and size as the
        first registration.

        Returns:
            None
        """
        # 尚未提交的Epilogue须由调用者先wait；已提交的任务在销毁前等待完成。
        for event in self._moe_epilogue_events:
            event._check_not_failed()
        torch._check(
            all(event._completion_recorded for event in self._moe_epilogue_events),
            lambda: (
                "A deferred MoE epilogue has not been submitted. "
                "Please call current_stream_wait() on its launch stream before destroying ElasticBuffer."
            ),
        )
        for event in self._moe_epilogue_events:
            event._completion.synchronize()
        if self._runtime is not None:
            self._runtime.destroy()
            self._runtime = None
        for event in tuple(self._moe_epilogue_events):
            event._release()
        if self._host_pinned_counter is not None:
            del self._host_pinned_counter
        self._host_pinned_counter = None
        self._engram_context_tensor = None
        self._engram_hidden_size = None
        self._engram_num_entries = None
        self._engram_dtype = None
        self._engram_sf_dtype = torch.float32
        self._engram_sf_packs = 0
        self._engram_fetch_in_progress = False
        self._engram_storage_ref = None
        self._engram_sf_ref = None
        self._local_storage_addr = None
        self._local_sf_table_addr = None
        self._comm_buffer_size = 0
        self._rank_size = 0
        self._ranks_per_supernode = None
        self._engram_sf = None

    def _check_engram_fetch_grad(
        self, grad_fetched: torch.Tensor, fetch_ctx: EngramFetchCtx
    ) -> None:
        if not self._with_grad:
            raise RuntimeError(
                "engram_fetch_grad requires ElasticBuffer to be initialized with with_grad=True"
            )
        if grad_fetched.device.type != torch.device("npu").type:
            raise RuntimeError(
                f"grad_fetched must be on NPU, got device: {grad_fetched.device}"
            )
        if grad_fetched.dim() != 2:
            raise RuntimeError(
                f"grad_fetched must be 2D, got dimensions: {grad_fetched.dim()}"
            )
        if self._engram_fetch_in_progress:
            raise RuntimeError(
                "engram_fetch_grad must be called after the callable returned by engram_fetch."
            )
        if self._engram_context_tensor is None:
            raise RuntimeError(
                "engram_fetch_grad must be called after at least one engram_write"
            )
        expected_dtype = self._engram_dtype
        if self._engram_sf is not None:
            # 反向不做量化: 携带 SF 时正向为 fp8, 反向梯度仅支持已有类型 (bf16/fp16/fp32)
            if grad_fetched.dtype not in _ENGRAM_GRAD_DTYPES:
                raise RuntimeError(
                    f"grad_fetched dtype must be one of {_ENGRAM_GRAD_DTYPES}, got {grad_fetched.dtype}"
                )
        elif grad_fetched.dtype != expected_dtype:
            raise RuntimeError(
                f"grad_fetched dtype must match storage dtype ({expected_dtype}), got {grad_fetched.dtype}"
            )
        if fetch_ctx.perm.dim() != 1:
            raise RuntimeError(
                f"fetch_ctx.perm must be 1D, got dimensions: {fetch_ctx.perm.dim()}"
            )
        expected_num_tokens = fetch_ctx.perm.size(0)
        if grad_fetched.size(0) != expected_num_tokens:
            raise RuntimeError(
                f"grad_fetched row count ({grad_fetched.size(0)}) must match the number of tokens "
                f"fetched in forward pass ({expected_num_tokens})"
            )
        if grad_fetched.size(1) != self._engram_hidden_size:
            raise RuntimeError(
                f"grad_fetched hidden size ({grad_fetched.size(1)}) must match storage hidden size "
                f"({self._engram_hidden_size})"
            )
        for name, tensor in (
            ("perm", fetch_ctx.perm),
            ("send_counts", fetch_ctx.send_counts),
            ("recv_counts", fetch_ctx.recv_counts),
            ("recv_local_entry", fetch_ctx.recv_local_entry),
            ("num_recv", fetch_ctx.num_recv),
        ):
            if tensor.dtype != torch.int32:
                raise RuntimeError(
                    f"fetch_ctx.{name} dtype must be int32, got {tensor.dtype}"
                )
            if tensor.device.type != torch.device("npu").type:
                raise RuntimeError(
                    f"fetch_ctx.{name} must be on NPU, got device: {tensor.device}"
                )
            if tensor.dim() != 1:
                raise RuntimeError(
                    f"fetch_ctx.{name} must be 1D, got dimensions: {tensor.dim()}"
                )
        expected_send_words = self._rank_size * _ENGRAM_SLOT_WORDS
        if fetch_ctx.send_counts.size(0) != expected_send_words:
            raise RuntimeError(
                f"fetch_ctx.send_counts length ({fetch_ctx.send_counts.size(0)}) must equal "
                f"rank_size * {_ENGRAM_SLOT_WORDS} = {expected_send_words}"
            )
        if fetch_ctx.recv_counts.size(0) != self._rank_size:
            raise RuntimeError(
                f"fetch_ctx.recv_counts length ({fetch_ctx.recv_counts.size(0)}) must equal "
                f"rank_size ({self._rank_size})"
            )
        # 形状校验先行：num_recv 非 (1,) 时先于 .item() 报定制错误（否则 .item() 的 torch 通用
        # 异常先触发，掩没本处语义）。
        if fetch_ctx.num_recv.size(0) != 1:
            raise RuntimeError(
                f"fetch_ctx.num_recv length ({fetch_ctx.num_recv.size(0)}) must be 1"
            )
        max_recv_len = self._num_max_tokens_per_rank * self._rank_size
        runs = getattr(fetch_ctx, "_runs", None)
        if runs is not None:
            expected_words = _engram_run_words(
                expected_num_tokens, self._rank_size, max_recv_len
            )
            if (
                runs.dim() != 1
                or runs.numel() != expected_words
                or runs.dtype != torch.int32
                or runs.device != fetch_ctx.perm.device
                or fetch_ctx.recv_local_entry.size(0) != max_recv_len
            ):
                raise RuntimeError("invalid private Engram run context")
        if fetch_ctx.recv_local_entry.size(0) >= max_recv_len:
            if fetch_ctx.recv_local_entry.size(0) != max_recv_len:
                raise RuntimeError(
                    f"fetch_ctx.recv_local_entry length ({fetch_ctx.recv_local_entry.size(0)}) must equal "
                    f"num_max_tokens_per_rank * rank_size = {max_recv_len}"
                )
        else:
            actual_recv = int(fetch_ctx.num_recv.item())
            if fetch_ctx.recv_local_entry.size(0) < actual_recv:
                raise RuntimeError(
                    f"fetch_ctx.recv_local_entry length ({fetch_ctx.recv_local_entry.size(0)}) must cover "
                    f"num_recv ({actual_recv}); rail cap = dim0 (调试构造实际 totalRecv 需覆盖有效前缀)"
                )

    def _check_engram_fetch_ready(self, indices: torch.Tensor) -> None:
        if indices.device.type != torch.device("npu").type:
            raise RuntimeError(f"indices must be on NPU, got device: {indices.device}")
        if indices.dim() != 1:
            raise RuntimeError(f"indices must be 1D, got dimensions: {indices.dim()}")
        if indices.dtype != torch.int32:
            raise RuntimeError(f"indices dtype must be int32, got: {indices.dtype}")
        if not indices.is_contiguous():
            raise RuntimeError("indices must be contiguous")
        if self._runtime is None:
            raise RuntimeError(
                "engram_fetch cannot be called after destroy, please create a new ElasticBuffer instance"
            )
        if self._engram_context_tensor is None:
            raise RuntimeError(
                "engram_fetch must be called after at least one engram_write"
            )
        if self._engram_fetch_in_progress:
            raise RuntimeError(
                "Cannot call engram_fetch while previous fetch callback is pending, "
                "please invoke the callback function returned by the previous engram_fetch first"
            )

    def _check_moe_epilogue_events(self, async_with_compute_stream):
        torch._check(
            isinstance(async_with_compute_stream, bool),
            lambda: (
                "async_with_compute_stream must be a boolean, "
                f"but got {type(async_with_compute_stream).__name__}."
            ),
        )
        # 同一通信组的ElasticBuffer实例共享MoE窗口，统一检查占用状态。
        for event in tuple(_moe_epilogue_events):
            if event._group_name != self._group_name:
                continue
            event._check_not_failed()
            # 完成事件尚未记录时，禁止下一轮操作覆盖窗口或状态槽。
            torch._check(
                event._completion_recorded,
                lambda: (
                    "A deferred MoE epilogue has not been submitted. "
                    "Please call current_stream_wait() on its launch stream "
                    "before another MoE operation on this process group."
                ),
            )
            if event._completion.query():
                # 非阻塞查询完成状态，避免在正常调用路径增加CPU等待。
                event._release()
            else:
                # 设备尚未完成时，仅允许同流依靠提交顺序复用窗口。
                torch._check(
                    torch.npu.current_stream() == event._stream,
                    lambda: (
                        "MoE operations must use the same stream while a deferred epilogue is in flight."
                    ),
                )

    def _reserve_moe_epilogue(self, async_with_compute_stream, keepalive):
        if not async_with_compute_stream:
            return None
        # 主阶段下发前登记占用，后续准备或提交失败时仍保留资源。
        event = _EPEpilogueEvent(self, keepalive)
        self._moe_epilogue_events.append(event)
        _moe_epilogue_events.add(event)
        return event

    def _ensure_moe_config(self):
        torch._check(
            self._runtime is not None, lambda: "ElasticBuffer has been destroyed."
        )
        moe_args = (self._num_max_tokens_per_rank, self._hidden, self._num_topk)
        moe_arg_names = ("num_max_tokens_per_rank", "hidden", "num_topk")
        missing_args = [
            name for name, val in zip(moe_arg_names, moe_args) if val is None
        ]
        torch._check(
            len(missing_args) == 0,
            lambda: (
                "num_max_tokens_per_rank, hidden and num_topk "
                "must be specified to use MoE dispatch/combine, "
                f"missing: {', '.join(missing_args)}."
            ),
        )

    def _prepare_dispatch_args(
        self,
        x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        topk_idx: Optional[torch.Tensor],
        topk_weights: Optional[torch.Tensor],
        handle: Optional[EPHandle],
        num_experts: Optional[int],
        num_max_tokens_per_rank: Optional[int],
        expert_alignment: Optional[int],
        do_cpu_sync: Optional[bool],
    ) -> _DispatchArgs:
        x, scales = x if isinstance(x, tuple) else (x, None)
        if handle is not None:
            torch._check(
                (topk_idx is None), lambda: ("topk_idx is not supported when cached.")
            )
            torch._check(
                (
                    (topk_weights is None)
                    or (
                        isinstance(topk_weights, torch.Tensor)
                        and tuple(topk_weights.shape) == tuple(handle.topk_idx.shape)
                    )
                ),
                lambda: (
                    f"cached topk_weights shape must match handle.topk_idx "
                    f"{tuple(handle.topk_idx.shape)}, got "
                    f"{getattr(topk_weights, 'shape', None)}"
                ),
            )
            torch._check(
                ((do_cpu_sync is None) or (do_cpu_sync is False)),
                lambda: ("do_cpu_sync is not supported when cached."),
            )
            capacity = handle.recv_src_metadata.shape[0]
            packed_metadata = _checked_handle_metadata_buffer(
                handle,
                capacity,
                self._ep_world_size,
                handle.topk_idx.numel(),
                x.device,
            )
            torch._check(
                x.shape[0] == handle.topk_idx.shape[0],
                lambda: (
                    "cached x token count must equal handle.topk_idx token count, "
                    f"but got {x.shape[0]} and {handle.topk_idx.shape[0]}."
                ),
            )
            return _DispatchArgs(
                x,
                scales,
                handle.topk_idx,
                handle.dst_buffer_slot_idx,
                handle.route_count,
                handle.route_dst_scaleout,
                handle.route_scaleout_slot,
                packed_metadata,
                handle.num_recv_tokens_per_rank,
                handle.num_recv_tokens_per_expert,
                handle.num_experts,
                handle.num_max_tokens_per_rank,
                handle.expert_alignment,
                False,
                capacity,
            )

        torch._check(
            (topk_idx is not None), lambda: ("topk_idx are required when no-cached.")
        )
        torch._check(
            (num_experts is not None),
            lambda: ("num_experts must be specified when no-cached."),
        )
        return _DispatchArgs(
            x,
            scales,
            topk_idx,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            num_experts,
            num_max_tokens_per_rank
            if num_max_tokens_per_rank is not None
            else self._num_max_tokens_per_rank,
            1 if expert_alignment is None else expert_alignment,
            True if do_cpu_sync is None else do_cpu_sync,
            None,
        )

    def _prepare_host_counter(self, do_cpu_sync: bool) -> int:
        if not do_cpu_sync:
            return 0
        if self._host_pinned_counter is None:
            _elastic_buffer_ops = _elastic_buffer_op_builder.load()
            self._host_pinned_counter = _elastic_buffer_ops.HostPinnedCounter()
        self._host_pinned_counter.reset()
        return self._host_pinned_counter.device_ptr()

    def _get_dispatch_recv_count(self, args: _DispatchArgs) -> int:
        if args.cached_output_capacity is not None:
            return args.cached_output_capacity
        if args.do_cpu_sync:
            return self._host_pinned_counter.spin_wait()
        return (
            self._ep_world_size
            * args.num_max_tokens_per_rank
            * min(self._num_topk, args.num_experts // self._ep_world_size)
        )

    def _allocate_dispatch_outputs(
        self, args: _DispatchArgs, actual_a: int, topk_weights: Optional[torch.Tensor]
    ):
        recv_x = torch.empty(
            (actual_a, self._hidden), dtype=args.x.dtype, device=args.x.device
        )
        _, packed_elements = _metadata_buffer_layout(
            actual_a, self._ep_world_size, args.topk_idx.numel()
        )
        recv_src_meta = torch.empty(
            (packed_elements,), dtype=torch.int32, device=args.x.device
        )
        recv_topk_weights = (
            None
            if topk_weights is None
            else torch.empty((actual_a,), dtype=torch.float32, device=args.x.device)
        )
        recv_scales = (
            None
            if args.scales is None
            else torch.empty(
                (actual_a, args.scales.shape[1]),
                dtype=args.scales.dtype,
                device=args.x.device,
            )
        )
        return recv_x, recv_src_meta, recv_topk_weights, recv_scales

    def _make_dispatch_handle(
        self,
        args: _DispatchArgs,
        dst_slot: torch.Tensor,
        recv_src_meta: torch.Tensor,
        capacity: int,
        num_recv_per_rank: torch.Tensor,
        num_recv_per_expert: torch.Tensor,
        route_count: torch.Tensor,
        route_dst_scaleout: torch.Tensor,
        route_scaleout_slot: torch.Tensor,
    ) -> EPHandle:
        metadata_rows, rank_offsets = _metadata_buffer_views(
            recv_src_meta, capacity, self._ep_world_size, args.topk_idx.numel()
        )
        topk_idx = (
            args.topk_idx
            if args.cached_output_capacity is not None
            else args.topk_idx.clone()
        )
        return EPHandle(
            dst_buffer_slot_idx=dst_slot,
            recv_src_metadata=metadata_rows,
            recv_rank_offsets=rank_offsets,
            recv_metadata_buffer=recv_src_meta,
            num_recv_tokens_per_rank=num_recv_per_rank,
            num_recv_tokens_per_expert=num_recv_per_expert,
            num_experts=args.num_experts,
            expert_alignment=args.expert_alignment,
            num_max_tokens_per_rank=args.num_max_tokens_per_rank,
            topk_idx=topk_idx,
            route_count=route_count,
            route_dst_scaleout=route_dst_scaleout,
            route_scaleout_slot=route_scaleout_slot,
        )

    def _unpack_bias(self, bias):
        if bias is None:
            return None, None
        if isinstance(bias, torch.Tensor):
            return bias, None
        if isinstance(bias, tuple) and len(bias) == 2:
            return bias[0], bias[1]
        raise TypeError(f"unsupported bias type: {type(bias)}")
