# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import logging
import os

import torch
from cann_ops_transformer.op_builder import OpBuilder, get_as_library


_LOGGER = logging.getLogger(__name__)


def _run_urma_setup_step(store, key, rank, world_size, action):
    result = None
    error = ""
    try:
        result = action()
    except Exception as exc:
        error = str(exc).partition("\n")[0] or type(exc).__name__
    keys = [f"{key}/{peer}" for peer in range(world_size)]
    store.set(keys[rank], error)
    store.wait(keys)
    errors = [store.get(peer_key).decode() for peer_key in keys]
    return result, "; ".join(
        f"rank {peer}: {error}" for peer, error in enumerate(errors) if error
    )


def _try_urma_context(manager, store, key, rank, world_size, name, writers):
    if rank == 0:
        try:
            root_info = b"\x00" + manager.create_urma_root_info()
        except Exception as exc:
            root_info = b"\x01" + str(exc).encode()
        store.set(f"{key}/root", root_info)
    root_info = store.get(f"{key}/root")
    context = None
    if root_info[:1] == b"\x00":
        _, open_error = _run_urma_setup_step(
            store,
            f"{key}/open",
            rank,
            world_size,
            lambda: manager.open_urma_communicator(
                root_info[1:], rank, name == "FullMesh", writers
            ),
        )
        error = open_error
        if open_error == "":
            context, build_error = _run_urma_setup_step(
                store,
                f"{key}/build",
                rank,
                world_size,
                manager.create_context,
            )
            error = build_error
    else:
        error = f"rank 0: {root_info[1:].decode()}"
    if error == "":
        return context, ""

    _, cleanup_error = _run_urma_setup_step(
        store, f"{key}/cleanup", rank, world_size, manager.destroy
    )
    if cleanup_error:
        raise RuntimeError(
            f"{name} URMA setup failed ({error}); cleanup failed ({cleanup_error})"
        )
    return None, error


def _create_urma_context_with_fallback(
    manager, group, rank, world_size, get_requested_writers, *, context_key
):
    # 各 Rank 通过 EP 组的 Host Store 汇总结果。候选通信域清理完毕后再尝试下一种拓扑。
    store = torch.distributed.distributed_c10d._get_process_group_store(group)
    sequence = store.add(f"{context_key}/setup_sequence/{rank}", 1)
    prefix = f"{context_key}/setup/{sequence}"

    def prepare_writers():
        store.set(f"{prefix}/requested_writers/{rank}", str(get_requested_writers()))

    _, error = _run_urma_setup_step(
        store, f"{prefix}/writers", rank, world_size, prepare_writers
    )
    if error:
        if rank == 0:
            _LOGGER.warning(
                "URMA context unavailable (%s); using the default communication context",
                error,
            )
        return manager.create_context()
    writer_counts = [
        int(store.get(f"{prefix}/requested_writers/{peer}"))
        for peer in range(world_size)
    ]
    if 0 in writer_counts:
        return manager.create_context()
    writers = writer_counts[0]
    if any(peer_writers != writers for peer_writers in writer_counts):
        if rank == 0:
            _LOGGER.warning(
                "URMA writer counts differ by rank (%s); using the default communication context",
                writer_counts,
            )
        return manager.create_context()
    for name in ("CLOS", "FullMesh"):
        context, error = _try_urma_context(
            manager, store, f"{prefix}/{name}", rank, world_size, name, writers
        )
        if context is not None:
            return context
        if rank == 0:
            _LOGGER.warning(
                "%s URMA setup failed (%s); trying %s",
                name,
                error,
                "FullMesh URMA"
                if name == "CLOS"
                else "the default communication context",
            )
    return manager.create_context()


class CommContextOpBuilder(OpBuilder):
    def __init__(self):
        super(CommContextOpBuilder, self).__init__("comm_context", category="mc2")

    def sources(self):
        sources = ["csrc/mc2/comm_context.cpp", "csrc/mc2/moe_shared_jetty_adapter.cpp"]
        if any(
            os.path.isfile(os.path.join(path, "adv_api/hcomm/hcomm_host.h"))
            for path in self.include_paths()
        ):
            sources.append("csrc/mc2/moe_shared_jetty_context.cpp")
        return sources

    def include_paths(self):
        paths = super().include_paths()
        return paths + [
            os.path.join(self._cann_path, path)
            for path in (
                "include/hcomm",
                "pkg_inc",
                "asc/include",
                "asc/include/comm_api",
            )
        ]

    def extra_ldflags(self):
        flags = super().extra_ldflags()
        if os.path.isfile(os.path.join(self._cann_path, "lib64", "libhcomm.so")):
            flags.append("-lhcomm")
        return flags

    def schema(self):
        return None

    def register_meta(self):
        pass


comm_context_op_builder = CommContextOpBuilder()
comm_context_op_builder._ensure_initialized()


class _LazyClassProxy:
    def __init__(self, name, builder):
        self._name = name
        self._builder = builder
        self._real_cls = None

    def __call__(self, *args, **kwargs):
        return self._ensure_loaded()(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._ensure_loaded(), name)

    def _ensure_loaded(self):
        if self._real_cls is None:
            self._real_cls = getattr(self._builder.load(), self._name)
        return self._real_cls


def __getattr__(name):
    if name == "CommContextManager":
        return _LazyClassProxy("CommContextManager", comm_context_op_builder)
    raise AttributeError(f"module '{__name__}' has no attribute {name}")
