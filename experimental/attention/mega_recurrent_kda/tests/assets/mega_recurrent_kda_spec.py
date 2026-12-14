# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Expose MegaKDA's original-CSV specification from the standard assets directory."""

import importlib.util
import sys
from pathlib import Path

# CANN also installs a top-level "impl" package. Keep the synced peer private.
_PACKAGE = "_mega_recurrent_kda_ttk_impl"
_IMPL = Path(__file__).with_name("impl")
if _PACKAGE not in sys.modules:
    _spec = importlib.util.spec_from_file_location(
        _PACKAGE, _IMPL / "__init__.py", submodule_search_locations=[str(_IMPL)]
    )
    _module = importlib.util.module_from_spec(_spec)
    sys.modules[_PACKAGE] = _module
    _spec.loader.exec_module(_module)

adapter = importlib.import_module(f"{_PACKAGE}.mega_recurrent_kda_ttk")
MegaRecurrentKdaTestSpec = adapter.MegaRecurrentKdaTestSpec
__spec__ = {
    "torch.ops.cann_ops_transformer.mega_recurrent_kda": "MegaRecurrentKdaTestSpec",
}

# XPU imports by file stem. Keep this name specific to MegaKDA to avoid spec.py collisions.
_IS_TTK_CLIENT = __name__.startswith("ttk_test_spec_")
if _IS_TTK_CLIENT:
    adapter.register_ttk_api()
