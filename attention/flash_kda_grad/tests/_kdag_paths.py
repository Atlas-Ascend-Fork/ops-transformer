# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Load this operator's sibling modules without relying on the old repository."""

import hashlib
import importlib.util
from importlib.machinery import ModuleSpec
import os
from pathlib import Path
import sys

OPERATOR_ROOT = Path(__file__).resolve().parents[1]


def resolve_backward_architecture():
    """Use the same device selection for the operator and its TTK peer."""
    requested = os.environ.get("FLASH_KDA_ARCH")
    if requested not in (None, "arch35", "arch92"):
        raise ValueError("FLASH_KDA_ARCH must be arch35 or arch92")
    import torch

    npu = getattr(torch, "npu", None)
    if npu is None or not npu.is_available():
        return requested or "arch35"

    from cannbotdsl import get_platform_info

    with npu.device(npu.current_device()):
        target = get_platform_info(force_refresh=True).npu_arch
    selected = {"dav-3510": "arch35", "dav-9201": "arch92"}.get(target)
    if selected is None:
        raise ValueError(f"FlashKDA Grad does not support NPU architecture {target!r}")
    if requested is not None and requested != selected:
        raise ValueError(
            f"FLASH_KDA_ARCH={requested} does not match NPU architecture {target}"
        )
    return selected


def load_sample(relative_path):
    relative = Path(relative_path)
    if len(relative.parts) != 2 or relative.suffix != ".py":
        raise ValueError(f"expected operator/module.py, got {relative_path!r}")
    operator, filename = relative.parts
    if operator == "flash_kda_grad":
        architecture = resolve_backward_architecture()
        root = OPERATOR_ROOT / "op_dsl" / architecture
    elif operator == "flash_kda_fwd":
        external = os.environ.get("KDA_DSL_ROOT")
        if not external:
            raise FileNotFoundError(
                "The optional forward operator is not bundled. Set KDA_DSL_ROOT "
                "to a compatible CANNBotDSL checkout for forward integration tests."
            )
        root = Path(external).expanduser().resolve() / "samples" / operator
    else:
        raise ValueError(f"unsupported operator {operator!r}")
    path = root / filename
    if not path.is_file():
        raise FileNotFoundError(path)
    # Isolate checkouts as well as sibling imports; never fall back to an installed wheel.
    key = hashlib.sha256(str(root).encode()).hexdigest()[:16]
    prefix = f"_cannbot_kdag_{key}"
    if prefix not in sys.modules:
        package_spec = ModuleSpec(prefix, loader=None, is_package=True)
        package_spec.submodule_search_locations = [str(root)]
        sys.modules[prefix] = importlib.util.module_from_spec(package_spec)
    name = f"{prefix}.{relative.stem}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load operator {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module
