# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
from .mega_mhc import mega_mhc
from . import graph_convert_mega_mhc

__all__ = ["mega_mhc"]

if graph_convert_mega_mhc._TORCHAIR_AVAILABLE:
    from .graph_convert_mega_mhc import convert_mega_mhc

    __all__.append("convert_mega_mhc")
