# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Collect the eight Quant MLA L2 slots in an unmodified ops-test-kit worker."""

import logging
from functools import wraps
from inspect import signature


_API = "torch.ops.cann_ops_transformer.quant_mla_prolog"


def enable(spec):
    """Install once on the worker's Torch adapter unless TTK handles output hooks."""
    from ttk.core_modules.common.plugin import SpecResolver
    from ttk.switches import get_global_storage

    if (
        hasattr(SpecResolver, "resolve_eager_outputs")
        or not get_global_storage().eager_enabled
    ):
        return

    from ttk.core_modules.framework_api.adapter import get_adapter

    adapter = get_adapter("torch")
    original = adapter.eager_rounds
    enabled = getattr(original, "_quant_mla_prolog_specs", ())
    if spec in enabled:
        return
    required = {
        "ctx",
        "api_name",
        "args",
        "kwargs",
        "inplace_input_indexes",
        "backward_mode",
    }
    if not required.issubset(signature(original).parameters):
        raise RuntimeError(
            "Unsupported TTK eager_rounds signature for Quant MLA L2. "
            "Use ops-test-kit fab3b0e or run --aclgraph --eager=false."
        )

    @wraps(original)
    def rounds(ctx, **options):
        if options["api_name"] != _API or options["backward_mode"]:
            return original(ctx, **options)
        # The ABI plugin uses the same operator but retains the five physical slots.
        resolver = SpecResolver(_API, "e2e", ctx.switches.plugin_path)
        if resolver.resolve_npu_preprocess() is not spec.npu_preprocess:
            return original(ctx, **options)
        indexes = tuple(options["inplace_input_indexes"] or ())
        if indexes and indexes != (11,):
            raise ValueError("Quant MLA L2 requires inplace_input_indexes=(11,)")

        args, kwargs = options["args"], options["kwargs"]
        if not indexes:
            # Older CSVs omit the column. Reuse schema-derived clones when available.
            if 11 not in adapter.mutable_slots(_API)[0]:
                options["mutable_loader"] = ctx.backend.prepare_mutable_rounds(
                    args, kwargs, {11}, ctx.warmup_count + ctx.run_count
                )
            options["inplace_input_indexes"] = (11,)
        before, named = tuple(args), dict(kwargs)
        # fab3b0e has already prepared the per-round Cache clones in run_eager.
        # The index here controls host readback and MD5 only. Avoid copying
        # up to 16 GiB of unused raw Cache unless TTK needs it for determinism.
        if ctx.deterministic_level <= 0:
            options["inplace_input_indexes"] = ()
        result, raw_host, hashes = original(ctx, **options)
        del raw_host
        if len(result) != 4:
            raise RuntimeError("Expected four public Quant MLA returns from TTK")
        with ctx.backend.device_scope(ctx.dev_id):
            views = spec.eager_outputs(result, args, kwargs, before, named)
            host = ctx.backend.result_to_numpy(views)
        if len(views) != 8 or len(host) != 8:
            raise RuntimeError("Incomplete Quant MLA L2 Eager outputs")
        return views, host, hashes

    rounds._quant_mla_prolog_specs = (*enabled, spec)
    adapter.eager_rounds = rounds
    logging.info("Quant MLA Prolog enabled Eager L2 output collection for stock TTK")
