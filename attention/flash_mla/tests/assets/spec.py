# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""TTK plugin for the metadata-first FlashMla API."""

import importlib.util
from pathlib import Path
import sys


_PACKAGE = "_flash_mla_ttk_impl"
_IMPL = Path(__file__).with_name("impl")
if _PACKAGE not in sys.modules:
    _spec = importlib.util.spec_from_file_location(
        _PACKAGE, _IMPL / "__init__.py", submodule_search_locations=[str(_IMPL)]
    )
    _module = importlib.util.module_from_spec(_spec)
    sys.modules[_PACKAGE] = _module
    _spec.loader.exec_module(_module)


def _load(stem):
    return importlib.import_module(f"{_PACKAGE}.{stem}")


_inputs = _load("inputs")
_third_party = _load("third_party")


class FlashMlaSpec:
    @staticmethod
    def golden(*args, **kwargs):
        return _load("golden").cpu_flash_mla(*_inputs.hook_args(args, kwargs), **kwargs)

    @staticmethod
    def customize_inputs(*args, **kwargs):
        return _inputs.customize_inputs(*_inputs.hook_args(args, kwargs), **kwargs)

    third_party = {"torch": _third_party.FlashMlaThirdParty}
    tolerance = {
        dtype: {"standard": "close", "level": "L2"}
        for dtype in ("float16", "bfloat16", "float32")
    }

    pre_compare = staticmethod(_third_party.pre_compare)
    npu_preprocess = staticmethod(_inputs.npu_preprocess)


__spec__ = {
    "torch.ops.cann_ops_transformer.flash_mla": "FlashMlaSpec",
}
