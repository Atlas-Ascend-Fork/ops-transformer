# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
"""Public PyTorch entry points for fixed-owner MegaMoE training."""

import sys

from .op_dsl import megamoe_train_forward_no_moonep_dsl as _implementation

# The wheel entry point exports the module under the operator directory name.
megamoe_train_forward_no_moonep_dsl = sys.modules[__name__]
__all__ = ["megamoe_train_forward_no_moonep_dsl"]


def __getattr__(name):
    if name not in _implementation.__all__:
        raise AttributeError(name)
    return getattr(_implementation, name)
