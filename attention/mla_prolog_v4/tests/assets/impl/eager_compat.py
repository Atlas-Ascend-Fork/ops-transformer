# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Collect MLA L2 views after the stock ops-test-kit fab3b0e Eager runner."""

import logging
from functools import wraps
from inspect import signature


_API = "torch.ops.cann_ops_transformer.mla_prolog_v2"


def enable(spec):
    """Install once per NPU worker. A native output hook takes precedence."""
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
    enabled = getattr(original, "_mla_prolog_v4_specs", ())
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
            "Unsupported TTK eager_rounds signature for MLA L2. "
            "Use ops-test-kit fab3b0e or run --aclgraph --eager=false."
        )

    @wraps(original)
    def rounds(ctx, **options):
        if options["api_name"] != _API or options["backward_mode"]:
            return original(ctx, **options)
        # The separate ABI plugin uses the same public API and keeps its physical outputs.
        resolver = SpecResolver(_API, "e2e", ctx.switches.plugin_path)
        if resolver.resolve_npu_preprocess() is not spec.npu_preprocess:
            return original(ctx, **options)
        indexes = tuple(options["inplace_input_indexes"] or ())
        if not indexes and 7 in adapter.mutable_slots(_API)[0]:
            # The schema already made TTK clone kv_cache for each round.
            # Older CSVs omit the index needed for host readback and MD5.
            options["inplace_input_indexes"] = (7,)
        elif indexes != (7,):
            raise ValueError("MLA L2 requires inplace_input_indexes=(7,)")

        # TTK replaces args[7] with a fresh clone per round. Keep the source
        # for the storage guard and leave timing and raw determinism hashes to TTK.
        args, kwargs = options["args"], options["kwargs"]
        before, named = tuple(args), dict(kwargs)
        result, host, hashes = original(ctx, **options)
        if len(result) != 3 or len(host) != 4:
            raise RuntimeError(
                "Expected three MLA returns and the in-place Cache from TTK"
            )
        mode = args[9] if len(args) == 10 else kwargs["qkv_quant_mode"]
        # Mode 0 checks the storage guard and reuses the four physical results.
        # For quantized modes release the raw host copy before expanding Q.
        if mode:
            host = None
        with ctx.backend.device_scope(ctx.dev_id):
            views = spec.eager_outputs(result, args, kwargs, before, named)
            if host is None:
                host = ctx.backend.result_to_numpy(views)
        if len(host) != len(views) or len(host) != (7 if mode else 4):
            raise RuntimeError("Incomplete MLA L2 Eager outputs")
        return views, host, hashes

    rounds._mla_prolog_v4_specs = (*enabled, spec)
    adapter.eager_rounds = rounds
    logging.info("MLA Prolog V4 enabled Eager L2 output collection for stock TTK")
