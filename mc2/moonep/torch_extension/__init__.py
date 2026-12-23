# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""MoonEP operator adapter.

Shared infrastructure lives in ``op_dsl/``; operator implementations live in
sibling ``mc2/moonep_*`` directories. Both use flat module imports.
Direct source imports must add these directories to ``PYTHONPATH``;
the wheel adapter locates them automatically through ``sys.path``.

Imports are lazy (PEP 562): importing ``cann_ops_transformer.ops``
remains lightweight and does not require ``torch_npu``;
accessing a MoonEP API loads the accelerator runtime.
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))

# Wheel layout: <package>/moonep/op_dsl; source layout: <op>/op_dsl.
_IMPL_DIRS = (
    os.path.join(_HERE, "op_dsl"),
    os.path.join(os.path.dirname(_HERE), "op_dsl"),
)

_OP_DSL_DIR = None
for _impl_dir in _IMPL_DIRS:
    if os.path.isdir(_impl_dir):
        if _impl_dir not in sys.path:
            sys.path.insert(0, _impl_dir)
        _OP_DSL_DIR = _impl_dir
        break

# Operator modules share op_dsl's flat namespace. Probe the wheel root,
# source root, and fallback sibling root for each implementation directory.
_OP_DIRS = (
    "moonep_plan",
    "moonep_prefetch_weight",
    "moonep_reduce_grad",
)
_OP_IMPL_ROOTS = (
    os.path.dirname(os.path.dirname(_HERE)),  # source: mc2/<op>
    os.path.dirname(_HERE),  # fallback sibling of moonep/
)
if _OP_DSL_DIR is not None:
    # wheel: moonep/op_dsl/<opdir>
    _OP_IMPL_ROOTS = (_OP_DSL_DIR,) + _OP_IMPL_ROOTS
for _op_dir in _OP_DIRS:
    for _root in _OP_IMPL_ROOTS:
        _op_impl_dir = os.path.join(_root, _op_dir)
        if os.path.isdir(_op_impl_dir):
            if _op_impl_dir not in sys.path:
                sys.path.insert(0, _op_impl_dir)
            break

# Public attribute -> (module, attribute); None exposes the module itself.
_EXPORTS = {
    "Buffer": ("moonep_buffer", "Buffer"),
    "MoonepPlan": ("moonep_buffer", "MoonepPlan"),
    "create_moonep_context": ("moonep_context", "create_moonep_context"),
    "clear_moonep_context_cache": ("moonep_context", "clear_moonep_context_cache"),
    "moonep_plan": ("moonep_plan", "moonep_plan"),
    "prefetch_weight": ("moonep_prefetch_weight", "prefetch_weight"),
    "reduce_grad": ("moonep_reduce_grad", "reduce_grad"),
    "moonep_context": ("moonep_context", None),
    "moonep_layout": ("moonep_layout", None),
    "moonep_plan_module": ("moonep_plan", None),
    "moonep_comm": ("moonep_comm", None),
    "npu_blob": ("npu_blob", None),
    "prefetch_weight_module": ("moonep_prefetch_weight", None),
    "reduce_grad_module": ("moonep_reduce_grad", None),
}


def __getattr__(name):
    """Lazily import and cache an exported MoonEP attribute."""
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = target
    from importlib import import_module

    module = import_module(module_name)
    value = module if attribute is None else getattr(module, attribute)
    globals()[name] = value
    return value


def __dir__():
    """Return module attributes including lazily exported MoonEP names."""
    return sorted(set(globals()) | set(_EXPORTS))


# Entry point target is ``...ops.mc2.moonep:moonep``.
moonep = sys.modules[__name__]
