# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""MoonEP operator adapter.

The implementation is split: shared infrastructure lives in ``op_dsl/``
(``moonep_buffer`` / ``moonep_context`` / ``moonep_comm`` / ``moonep_layout`` /
``npu_blob``), while the per-operator modules live in sibling directories under
``mc2/`` (``moonep_plan`` / ``moonep_prefetch_weight`` / ``moonep_reduce_grad``).
All use flat module imports (``import moonep_plan``), so a direct source import
needs every one of these directories on ``PYTHONPATH``, e.g.
``PYTHONPATH=mc2/moonep/op_dsl:mc2/moonep_plan:mc2/moonep_prefetch_weight:mc2/moonep_reduce_grad``.
The Torch Extension wheel copies ``op_dsl/`` and the operator dirs next to this
file (``ops/mc2/moonep/op_dsl/``) and this adapter exposes each on ``sys.path``
before importing, so the wheel layout needs no manual ``PYTHONPATH``.

Imports are lazy (PEP 562): ``import cann_ops_transformer.ops`` must stay cheap
and must not fail on hosts without torch_npu — only touching a MoonEP API
pulls in the accelerator runtime.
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

# Per-operator implementation dirs (plan / prefetch_weight / reduce_grad) are
# split out of op_dsl into sibling operator directories under mc2/. They share
# the flat module namespace with op_dsl (e.g. ``import moonep_prefetch_weight``), so
# they must be importable alongside it. Source layout places them as siblings of
# moonep/ (mc2/<op>, two levels up); the wheel packages them under
# moonep/op_dsl/<opdir>/ (see torch_extension setup.py), so both roots are probed.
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
    _OP_IMPL_ROOTS = (_OP_DSL_DIR,) + _OP_IMPL_ROOTS  # wheel: moonep/op_dsl/<opdir>
for _op_dir in _OP_DIRS:
    for _root in _OP_IMPL_ROOTS:
        _op_impl_dir = os.path.join(_root, _op_dir)
        if os.path.isdir(_op_impl_dir):
            if _op_impl_dir not in sys.path:
                sys.path.insert(0, _op_impl_dir)
            break

# Public attribute -> (module, attribute).  ``None`` exposes the module itself.
_EXPORTS = {
    "Buffer": ("moonep_buffer", "Buffer"),
    "MoonepPlan": ("moonep_buffer", "MoonepPlan"),
    "create_moonep_context": ("moonep_context", "create_moonep_context"),
    "moonep_plan": ("moonep_plan", "moonep_plan"),
    "prefetch_weight": ("moonep_prefetch_weight", "prefetch_weight"),
    "reduce_grad": ("moonep_reduce_grad", "reduce_grad"),
    "moonep_context": ("moonep_context", None),
    "moonep_layout": ("moonep_layout", None),
    "moonep_plan_module": ("moonep_plan", None),
    # moonep_topology removed: the distributed connection-setup hook it relied on was
    # dropped in the dependency upgrade, so the module has no runtime meaning (URMA
    # connection setup handles layer selection natively) and nothing on the runtime path
    # references it.
    "moonep_comm": ("moonep_comm", None),
    "npu_blob": ("npu_blob", None),
    "prefetch_weight_module": ("moonep_prefetch_weight", None),
    "reduce_grad_module": ("moonep_reduce_grad", None),
}


def __getattr__(name):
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
    return sorted(set(globals()) | set(_EXPORTS))


# Entry point target is ``...ops.mc2.moonep:moonep``.
moonep = sys.modules[__name__]
